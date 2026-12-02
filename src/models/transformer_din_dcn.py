from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.din import TargetAttention


class ScaledDotTargetAttention(nn.Module):
    """Fast scaled dot-product target attention (10-20x faster than MLP attention on GPU)."""

    def __init__(self, embed_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.scale = embed_dim ** -0.5
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        q = self.q_proj(query).unsqueeze(1)  # (B, 1, D)
        k = self.k_proj(keys)  # (B, L, D)
        scores = torch.bmm(q, k.transpose(1, 2)).squeeze(1) * self.scale  # (B, L)
        scores = scores.masked_fill(~mask, -1e4)
        weights = self.dropout(torch.softmax(scores, dim=-1)) * mask.float()
        return torch.bmm(weights.unsqueeze(1), keys).squeeze(1)


class LowRankCrossNetworkV2(nn.Module):
    """DCN-v2 low-rank mixture-free cross network with LayerNorm for AMP stability."""

    def __init__(self, in_dim: int, num_layers: int = 3, rank: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.v_layers = nn.ModuleList([nn.Linear(in_dim, rank, bias=False) for _ in range(num_layers)])
        self.u_layers = nn.ModuleList([nn.Linear(rank, in_dim, bias=True) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(in_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        xl = x0
        for v, u, norm in zip(self.v_layers, self.u_layers, self.norms):
            cross = x0 * u(self.dropout(v(xl)))
            xl = norm(xl + cross)
        return xl


def _cosine_sim_stats(
    query: torch.Tensor,
    keys: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute [max_sim, mean_sim, last_sim] in float32 between target and history."""
    q = F.normalize(query.float(), p=2, dim=-1, eps=1e-6)
    k = F.normalize(keys.float(), p=2, dim=-1, eps=1e-6)
    sim = torch.bmm(k, q.unsqueeze(-1)).squeeze(-1)  # (B, L)

    mask_f = mask.float()
    seq_len = mask_f.sum(dim=1).clamp(min=1.0)
    mean_sim = (sim * mask_f).sum(dim=1) / seq_len

    # For empty sequences, max_sim should be 0.0 instead of -1e4
    has_any = mask.any(dim=1)
    masked_sim = sim.masked_fill(~mask, -1e4)
    max_sim = torch.where(has_any, masked_sim.max(dim=1).values, torch.zeros_like(mean_sim))

    # Left-padded: index -1 is always the most recent item
    last_sim = sim[:, -1] * mask_f[:, -1]
    return torch.stack([max_sim, mean_sim, last_sim], dim=-1).to(query.dtype)


class TransformerDINDCN(nn.Module):
    """Single-NN Task 2 CTR model: Dual-Space (MM + ID + Tags) Transformer + DIN + DCN-v2."""

    def __init__(
        self,
        pretrained_item_emb: np.ndarray,
        item_tags_table: Optional[np.ndarray] = None,
        num_tags: int = 0,
        freeze_item_emb: bool = True,
        proj_dim: int = 128,
        id_emb_dim: int = 64,
        tag_emb_dim: int = 32,
        d_model: int = 128,
        max_seq_len: int = 64,
        transformer_layers: int = 2,
        transformer_heads: int = 4,
        transformer_ffn_dim: int = 256,
        dcn_cross_layers: int = 3,
        dcn_rank: int = 64,
        mlp_hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.2,
        id_dropout: float = 0.15,
        likes_cardinality: int = 0,
        views_cardinality: int = 0,
        side_emb_dim: int = 16,
        has_time_buckets: bool = True,
        num_time_buckets: int = 33,
    ) -> None:
        super().__init__()
        mlp_hidden_dims = mlp_hidden_dims or [512, 256, 128]
        self.max_seq_len = max_seq_len

        emb_tensor = torch.as_tensor(pretrained_item_emb, dtype=torch.float32)
        num_items_plus_pad, raw_dim = emb_tensor.shape

        # 1. Dual-Space Item Embeddings: Multimodal (frozen/projected) + Collaborative ID (learnable)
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

        # 2. Item Tags Lookup Table (stored as buffer; zero per-row RAM overhead)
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
        else:
            tag_emb_dim = 0

        # Fuse multimodal + ID + tag embeddings into unified token space
        fused_in = proj_dim + id_emb_dim + tag_emb_dim
        self.item_fuse = nn.Sequential(
            nn.Linear(fused_in, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # 3. Sequence Position (recency) & Time-Gap Embeddings
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        self.has_time_buckets = has_time_buckets
        if has_time_buckets:
            self.time_embedding = nn.Embedding(num_time_buckets, d_model, padding_idx=0)
            self.last_gap_embedding = nn.Embedding(num_time_buckets, side_emb_dim, padding_idx=0)
        else:
            self.time_embedding = None
            self.last_gap_embedding = None

        # 4. Pre-LN Transformer Encoder for Sequential Context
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

        # 5. Multi-Space Target Attention (DIN on Transformer + fast dot-product on MM & ID)
        self.att_trans = TargetAttention(embed_dim=d_model, hidden_dims=[64, 32], dropout=dropout * 0.5)
        self.att_mm = ScaledDotTargetAttention(embed_dim=proj_dim, dropout=dropout * 0.5)
        self.att_id = ScaledDotTargetAttention(embed_dim=id_emb_dim, dropout=dropout * 0.5)

        # 6. Side Features (likes_level, views_level)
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

        # Concatenate all features into DCN-v2 + Deep MLP input x0:
        # [target_tok, att_trans, last_out, mean_out, target_tok*att_trans, target_tok-att_trans] -> 6 * d_model
        # [target_mm, att_mm, target_mm*att_mm] -> 3 * proj_dim
        # [target_id, att_id, target_id*att_id] -> 3 * id_emb_dim
        # [mm_sim_stats(3), id_sim_stats(3), seq_len_feat(1)] -> 7
        # + side_total_dim
        x0_dim = 6 * d_model + 3 * proj_dim + 3 * id_emb_dim + 7 + side_total_dim
        self.x0_norm = nn.LayerNorm(x0_dim)

        # 7. Parallel DCN-v2 Cross Network + Deep MLP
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
        """Masked mean pooling over item tags for (...,) item indices."""
        tag_ids = self.item_tags_table[item_ids]  # (..., T)
        tag_vecs = self.tag_embedding(tag_ids)  # (..., T, D_tag)
        tag_mask = (tag_ids > 0).unsqueeze(-1).float()
        denom = tag_mask.sum(dim=-2).clamp(min=1.0)
        return (tag_vecs * tag_mask).sum(dim=-2) / denom

    def _encode_items(
        self, item_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mm = self.mm_proj(self.mm_embedding(item_ids))
        id_v = self.id_dropout(self.id_embedding(item_ids))
        if self.use_tags:
            tag_v = self._lookup_tags(item_ids)
            fused = self.item_fuse(torch.cat([mm, id_v, tag_v], dim=-1))
        else:
            fused = self.item_fuse(torch.cat([mm, id_v], dim=-1))
        return mm, id_v, fused

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        target_ids = batch["target_item"]  # (B,)
        seq_ids = batch["item_seq"]  # (B, L)
        seq_mask = batch["seq_mask"]  # (B, L) bool
        bsz, seq_len = seq_ids.shape

        target_mm, target_id, target_tok = self._encode_items(target_ids)
        seq_mm, seq_id, seq_tok = self._encode_items(seq_ids)

        # Add recency position embedding (left-padded: index L-1 is most recent)
        positions = torch.arange(seq_len, device=seq_ids.device).unsqueeze(0)
        pos_emb = self.pos_embedding(positions)
        trans_in = seq_tok + pos_emb

        if self.time_embedding is not None and "time_buckets" in batch:
            trans_in = trans_in + self.time_embedding(batch["time_buckets"])

        mask_f = seq_mask.unsqueeze(-1).float()
        trans_in = trans_in * mask_f

        # Guard against all-padding rows so Transformer softmax never produces NaN
        has_any = seq_mask.any(dim=1)
        key_pad_mask = ~seq_mask
        if not bool(has_any.all()):
            key_pad_mask = key_pad_mask.clone()
            key_pad_mask[~has_any, -1] = False

        trans_out = self.trans_norm(self.transformer(trans_in, src_key_padding_mask=key_pad_mask))
        trans_out = trans_out * mask_f

        # Sequence aggregations
        att_trans_out = self.att_trans(target_tok, trans_out, seq_mask)
        last_out = trans_out[:, -1, :] * mask_f[:, -1, :]
        seq_len_f = mask_f.sum(dim=1).clamp(min=1.0)
        mean_out = trans_out.sum(dim=1) / seq_len_f
        seq_len_feat = torch.log1p(seq_mask.float().sum(dim=1, keepdim=True)) / 4.2

        # Direct Dual-Space Target Attention + Cosine Similarity Statistics
        att_mm_out = self.att_mm(target_mm, seq_mm, seq_mask)
        att_id_out = self.att_id(target_id, seq_id, seq_mask)
        mm_sim_stats = _cosine_sim_stats(target_mm, seq_mm, seq_mask)
        id_sim_stats = _cosine_sim_stats(target_id, seq_id, seq_mask)

        features: List[torch.Tensor] = [
            target_tok,
            att_trans_out,
            last_out,
            mean_out,
            target_tok * att_trans_out,
            target_tok - att_trans_out,
            target_mm,
            att_mm_out,
            target_mm * att_mm_out,
            target_id,
            att_id_out,
            target_id * att_id_out,
            mm_sim_stats,
            id_sim_stats,
            seq_len_feat,
        ]

        if self.likes_emb is not None and "likes_level" in batch:
            likes_idx = batch["likes_level"].clamp(0, self.likes_emb.num_embeddings - 1)
            features.append(self.likes_emb(likes_idx))
        if self.views_emb is not None and "views_level" in batch:
            views_idx = batch["views_level"].clamp(0, self.views_emb.num_embeddings - 1)
            features.append(self.views_emb(views_idx))
        if self.last_gap_embedding is not None and "time_buckets" in batch:
            features.append(self.last_gap_embedding(batch["time_buckets"][:, -1]))

        x0 = self.x0_norm(torch.cat(features, dim=-1))
        cross_out = self.cross_net(x0)
        deep_out = self.deep_net(x0)
        logits = self.head(torch.cat([cross_out, deep_out], dim=-1)).squeeze(-1)
        return logits
