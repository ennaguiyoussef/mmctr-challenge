from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from src.models.din import TargetAttention
from src.models.transformer_din_dcn import (
    LowRankCrossNetworkV2,
    ScaledDotTargetAttention,
    _cosine_sim_stats,
)


class BSTTransformerDINDCN(nn.Module):
    """Phase 5 Single-NN CTR model: Target-Aware BST Transformer + Dual-Space DIN + DCN-v2."""

    def __init__(
        self,
        pretrained_item_emb: np.ndarray,
        item_tags_table: Optional[np.ndarray] = None,
        item_likes_table: Optional[np.ndarray] = None,
        item_views_table: Optional[np.ndarray] = None,
        item_freq_table: Optional[np.ndarray] = None,
        num_tags: int = 0,
        item_likes_cardinality: int = 0,
        item_views_cardinality: int = 0,
        freeze_item_emb: bool = True,
        proj_dim: int = 128,
        id_emb_dim: int = 64,
        tag_emb_dim: int = 24,
        item_pop_emb_dim: int = 8,
        d_model: int = 128,
        max_seq_len: int = 64,
        transformer_layers: int = 2,
        transformer_heads: int = 4,
        transformer_ffn_dim: int = 256,
        dcn_cross_layers: int = 4,
        dcn_rank: int = 96,
        mlp_hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.25,
        id_dropout: float = 0.30,
        likes_cardinality: int = 0,
        views_cardinality: int = 0,
        side_emb_dim: int = 16,
        has_time_buckets: bool = True,
        num_time_buckets: int = 33,
        has_temporal_context: bool = True,
    ) -> None:
        super().__init__()
        mlp_hidden_dims = mlp_hidden_dims or [512, 256, 128]
        self.max_seq_len = max_seq_len

        emb_tensor = torch.as_tensor(pretrained_item_emb, dtype=torch.float32)
        num_items_plus_pad, raw_dim = emb_tensor.shape

        # 1. Dual-Space Item Embeddings: Aligned Task 1 Multimodal + Learnable Collaborative ID
        self.mm_embedding = nn.Embedding.from_pretrained(
            emb_tensor,
            freeze=freeze_item_emb,
            padding_idx=0,
        )
        self.mm_proj = nn.Sequential(
            nn.Linear(raw_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

        self.id_embedding = nn.Embedding(num_items_plus_pad, id_emb_dim, padding_idx=0)
        nn.init.normal_(self.id_embedding.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.id_embedding.weight[0].zero_()
        self.id_dropout = nn.Dropout(id_dropout)

        # 2. Item Lookup Buffers (Tags + Per-Item Likes/Views + Train Frequency)
        self.use_tags = item_tags_table is not None and num_tags > 0
        if self.use_tags:
            self.register_buffer(
                "item_tags_table",
                torch.as_tensor(item_tags_table, dtype=torch.long),
                persistent=False,
            )
            self.tag_embedding = nn.Embedding(num_tags, tag_emb_dim, padding_idx=0)
            nn.init.normal_(self.tag_embedding.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.tag_embedding.weight[0].zero_()
            self.tag_overlap_emb = nn.Embedding(6, d_model, padding_idx=0)
        else:
            tag_emb_dim = 0
            self.tag_overlap_emb = None

        self.use_item_pop = (
            item_likes_table is not None
            and item_views_table is not None
            and item_likes_cardinality > 0
            and item_views_cardinality > 0
        )
        if self.use_item_pop:
            self.register_buffer(
                "item_likes_table",
                torch.as_tensor(item_likes_table, dtype=torch.long),
                persistent=False,
            )
            self.register_buffer(
                "item_views_table",
                torch.as_tensor(item_views_table, dtype=torch.long),
                persistent=False,
            )
            self.item_likes_emb = nn.Embedding(item_likes_cardinality, item_pop_emb_dim, padding_idx=0)
            self.item_views_emb = nn.Embedding(item_views_cardinality, item_pop_emb_dim, padding_idx=0)
            pop_dim = item_pop_emb_dim * 2
        else:
            pop_dim = 0

        # Persistent train-frequency buffer (366 KB; automatically restored from checkpoint at inference)
        freq_init = (
            torch.as_tensor(item_freq_table, dtype=torch.float32)
            if item_freq_table is not None
            else torch.zeros(num_items_plus_pad, dtype=torch.float32)
        )
        self.register_buffer("item_freq_table", freq_init, persistent=True)

        fused_in = proj_dim + id_emb_dim + tag_emb_dim + pop_dim + 1  # +1 for item_freq
        self.item_fuse = nn.Sequential(
            nn.Linear(fused_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # 3. Sequence Position, Segment (history=0, target=1), and Time-Gap Embeddings
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        self.seg_embedding = nn.Embedding(2, d_model)
        self.has_time_buckets = has_time_buckets
        if has_time_buckets:
            self.time_embedding = nn.Embedding(num_time_buckets, d_model, padding_idx=0)
            self.last_gap_embedding = nn.Embedding(num_time_buckets, side_emb_dim, padding_idx=0)
        else:
            self.time_embedding = None
            self.last_gap_embedding = None

        # 4. Target-Aware BST Transformer (input is [hist_seq, target_item] of length L + 1)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=transformer_heads,
            dim_feedforward=transformer_ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=transformer_layers,
            enable_nested_tensor=False,
        )
        self.trans_norm = nn.LayerNorm(d_model)

        # 5. Multi-Space Target Attention
        self.att_trans = TargetAttention(embed_dim=d_model, hidden_dims=[64, 32], dropout=dropout * 0.5)
        self.att_mm = ScaledDotTargetAttention(embed_dim=proj_dim, dropout=dropout * 0.5)
        self.att_id = ScaledDotTargetAttention(embed_dim=id_emb_dim, dropout=dropout * 0.5)

        # 6. Side & Temporal Context Embeddings
        side_total_dim = 0
        self.likes_emb = None
        if likes_cardinality > 0:
            self.likes_emb = nn.Embedding(likes_cardinality, side_emb_dim)
            side_total_dim += side_emb_dim
        self.views_emb = None
        if views_cardinality > 0:
            self.views_emb = nn.Embedding(views_cardinality, side_emb_dim)
            side_total_dim += side_emb_dim
        if has_time_buckets:
            side_total_dim += side_emb_dim  # last_gap_embedding

        self.has_temporal_context = has_temporal_context
        if has_temporal_context:
            self.hour_emb = nn.Embedding(24, 8)
            self.dow_emb = nn.Embedding(7, 8)
            side_total_dim += 16
        else:
            self.hour_emb = None
            self.dow_emb = None

        # Scalar engineered features:
        # mm_sim(3) + id_sim(3) + tag_overlap(4 if use_tags else 0) + repeat(2) + freq(2) + seq_len(1) + span(1)
        scalar_dim = 3 + 3 + (4 if self.use_tags else 0) + 2 + 2 + 1 + (1 if has_time_buckets else 0)

        # x0 layout:
        # [target_tok, bst_tgt_out, att_trans, last_out, mean_out, bst_tgt_out*att_trans, bst_tgt_out-att_trans] -> 7 * d_model
        # [target_mm, att_mm, target_mm*att_mm] -> 3 * proj_dim
        # [target_id, att_id, target_id*att_id] -> 3 * id_emb_dim
        # + scalar_dim + side_total_dim
        x0_dim = 7 * d_model + 3 * proj_dim + 3 * id_emb_dim + scalar_dim + side_total_dim
        self.x0_norm = nn.LayerNorm(x0_dim)

        # 7. Parallel 4-Layer Low-Rank DCN-v2 + Deep MLP
        self.cross_net = LowRankCrossNetworkV2(
            in_dim=x0_dim,
            num_layers=dcn_cross_layers,
            rank=dcn_rank,
            dropout=dropout * 0.5,
        )

        deep_layers: List[nn.Module] = []
        in_d = x0_dim
        for h_d in mlp_hidden_dims:
            deep_layers.append(nn.Linear(in_d, h_d))
            deep_layers.append(nn.LayerNorm(h_d))
            deep_layers.append(nn.SiLU())
            if dropout > 0.0:
                deep_layers.append(nn.Dropout(dropout))
            in_d = h_d
        self.deep_net = nn.Sequential(*deep_layers)

        self.head = nn.Linear(x0_dim + mlp_hidden_dims[-1], 1)

    def _lookup_tags(self, item_ids: torch.Tensor) -> torch.Tensor:
        tag_ids = self.item_tags_table[item_ids]
        tag_vecs = self.tag_embedding(tag_ids)
        tag_mask = (tag_ids > 0).unsqueeze(-1).float()
        return (tag_vecs * tag_mask).sum(dim=-2) / tag_mask.sum(dim=-2).clamp(min=1.0)

    def _encode_items(
        self, item_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mm = self.mm_proj(self.mm_embedding(item_ids))
        id_v = self.id_dropout(self.id_embedding(item_ids))
        freq_v = self.item_freq_table[item_ids].unsqueeze(-1).to(mm.dtype)
        parts = [mm, id_v, freq_v]
        if self.use_tags:
            parts.append(self._lookup_tags(item_ids))
        if self.use_item_pop:
            parts.append(self.item_likes_emb(self.item_likes_table[item_ids]))
            parts.append(self.item_views_emb(self.item_views_table[item_ids]))
        fused = self.item_fuse(torch.cat(parts, dim=-1))
        return mm, id_v, fused, freq_v.squeeze(-1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        target_ids = batch["target_item"]  # (B,)
        seq_ids = batch["item_seq"]  # (B, L)
        seq_mask = batch["seq_mask"]  # (B, L) bool
        bsz, seq_len = seq_ids.shape
        device = seq_ids.device

        target_mm, target_id, target_tok, target_freq = self._encode_items(target_ids)
        seq_mm, seq_id, seq_tok, seq_freq = self._encode_items(seq_ids)

        mask_f = seq_mask.unsqueeze(-1).to(seq_tok.dtype)
        seq_len_f = seq_mask.float().sum(dim=1).clamp(min=1.0)

        # On-the-fly Target-vs-History Tag Overlap
        tag_ov_stats = None
        per_pos_ov = None
        if self.use_tags:
            t_tags = self.item_tags_table[target_ids]  # (B, T)
            s_tags = self.item_tags_table[seq_ids]  # (B, L, T)
            matches = (s_tags.unsqueeze(-1) == t_tags.unsqueeze(1).unsqueeze(2)) & (
                s_tags.unsqueeze(-1) > 0
            )
            per_pos_ov = matches.any(dim=-1).sum(dim=-1).clamp(0, 5) * seq_mask.long()  # (B, L)
            ov_f = per_pos_ov.float()
            max_ov = ov_f.max(dim=1).values / 5.0
            mean_ov = ov_f.sum(dim=1) / seq_len_f / 5.0
            recent5_ov = ov_f[:, -5:].mean(dim=1) / 5.0
            frac_ov = (per_pos_ov > 0).float().sum(dim=1) / seq_len_f
            tag_ov_stats = torch.stack([max_ov, mean_ov, recent5_ov, frac_ov], dim=-1).to(seq_tok.dtype)

        # Build Target-Aware BST sequence: [hist_seq, target_item] of length L + 1
        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        hist_in = seq_tok + self.pos_embedding(positions) + self.seg_embedding.weight[0]
        if self.time_embedding is not None and "time_buckets" in batch:
            hist_in = hist_in + self.time_embedding(batch["time_buckets"])
        if self.tag_overlap_emb is not None and per_pos_ov is not None:
            hist_in = hist_in + self.tag_overlap_emb(per_pos_ov)
        hist_in = hist_in * mask_f

        tgt_in = (target_tok + self.seg_embedding.weight[1]).unsqueeze(1)  # (B, 1, D)
        bst_in = torch.cat([hist_in, tgt_in], dim=1)  # (B, L + 1, D)

        # Target token at index L is always unmasked -> zero chance of all-padding NaN
        tgt_unmask = torch.zeros((bsz, 1), dtype=torch.bool, device=device)
        bst_pad_mask = torch.cat([~seq_mask, tgt_unmask], dim=1)

        bst_out = self.trans_norm(self.transformer(bst_in, src_key_padding_mask=bst_pad_mask))
        hist_out = bst_out[:, :-1, :] * mask_f
        bst_tgt_out = bst_out[:, -1, :]

        # Sequence aggregations
        att_trans_out = self.att_trans(bst_tgt_out, hist_out, seq_mask)
        last_out = hist_out[:, -1, :] * mask_f[:, -1, :]
        mean_out = hist_out.sum(dim=1) / seq_len_f.unsqueeze(-1).to(hist_out.dtype)

        # Direct Dual-Space Target Attention + Cosine Similarity Statistics
        att_mm_out = self.att_mm(target_mm, seq_mm, seq_mask)
        att_id_out = self.att_id(target_id, seq_id, seq_mask)
        mm_sim_stats = _cosine_sim_stats(target_mm, seq_mm, seq_mask)
        id_sim_stats = _cosine_sim_stats(target_id, seq_id, seq_mask)

        # Repeat-watch + popularity + sequence stats
        is_rep = (seq_ids == target_ids.unsqueeze(1)) & seq_mask
        has_rep = is_rep.any(dim=1, keepdim=True).to(seq_tok.dtype)
        rep_cnt = torch.log1p(is_rep.float().sum(dim=1, keepdim=True)).to(seq_tok.dtype)
        seq_freq_mean = ((seq_freq * seq_mask.to(seq_freq.dtype)).sum(dim=1) / seq_len_f.to(seq_freq.dtype)).unsqueeze(-1)
        seq_len_feat = (torch.log1p(seq_mask.float().sum(dim=1, keepdim=True)) / 4.2).to(seq_tok.dtype)

        features: List[torch.Tensor] = [
            target_tok,
            bst_tgt_out,
            att_trans_out,
            last_out,
            mean_out,
            bst_tgt_out * att_trans_out,
            bst_tgt_out - att_trans_out,
            target_mm,
            att_mm_out,
            target_mm * att_mm_out,
            target_id,
            att_id_out,
            target_id * att_id_out,
            mm_sim_stats,
            id_sim_stats,
            has_rep,
            rep_cnt,
            target_freq.unsqueeze(-1),
            seq_freq_mean,
            seq_len_feat,
        ]
        if tag_ov_stats is not None:
            features.append(tag_ov_stats)
        if self.has_time_buckets:
            span = (
                batch["session_span"].unsqueeze(-1).to(seq_tok.dtype)
                if "session_span" in batch
                else torch.zeros((bsz, 1), dtype=seq_tok.dtype, device=device)
            )
            features.append(span)

        if self.likes_emb is not None and "likes_level" in batch:
            likes_idx = batch["likes_level"].clamp(0, self.likes_emb.num_embeddings - 1)
            features.append(self.likes_emb(likes_idx))
        if self.views_emb is not None and "views_level" in batch:
            views_idx = batch["views_level"].clamp(0, self.views_emb.num_embeddings - 1)
            features.append(self.views_emb(views_idx))
        if self.last_gap_embedding is not None and "time_buckets" in batch:
            features.append(self.last_gap_embedding(batch["time_buckets"][:, -1]))
        if self.has_temporal_context and self.hour_emb is not None and self.dow_emb is not None:
            features.append(self.hour_emb(batch["hour_of_day"].clamp(0, 23)))
            features.append(self.dow_emb(batch["day_of_week"].clamp(0, 6)))

        x0 = self.x0_norm(torch.cat(features, dim=-1))
        cross_out = self.cross_net(x0)
        deep_out = self.deep_net(x0)
        return self.head(torch.cat([cross_out, deep_out], dim=-1)).squeeze(-1)
