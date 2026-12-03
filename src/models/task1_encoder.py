from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.task1_loader import Task1MultimodalStore


class MultimodalItemEncoder(nn.Module):
    """4-modality gated encoder (+ optional regularized collaborative residual) -> L2-norm 128-d."""

    def __init__(
        self,
        store: Task1MultimodalStore,
        output_dim: int = 128,
        hidden_dim: int = 256,
        tag_emb_dim: int = 32,
        side_emb_dim: int = 16,
        dropout: float = 0.15,
        use_collab_residual: bool = False,
        collab_dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.use_collab_residual = bool(use_collab_residual)

        self.register_buffer("txt_table", torch.from_numpy(store.txt_emb), persistent=False)
        self.register_buffer("img_table", torch.from_numpy(store.img_emb), persistent=False)
        self.register_buffer("base_table", torch.from_numpy(store.base_emb), persistent=False)
        self.register_buffer("tags_table", torch.from_numpy(store.item_tags).long(), persistent=False)
        self.register_buffer("likes_table", torch.from_numpy(store.likes_level).long(), persistent=False)
        self.register_buffer("views_table", torch.from_numpy(store.views_level).long(), persistent=False)

        if self.use_collab_residual:
            self.collab_emb = nn.Embedding(store.num_items + 1, output_dim, padding_idx=0)
            nn.init.normal_(self.collab_emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.collab_emb.weight[0].zero_()
            self.collab_drop = nn.Dropout(collab_dropout)
            self.collab_scale = nn.Parameter(torch.tensor(0.3))
        else:
            self.collab_emb = None
            self.collab_drop = None
            self.collab_scale = None

        self.txt_proj = nn.Sequential(
            nn.LayerNorm(store.txt_dim),
            nn.Linear(store.txt_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )
        self.img_proj = nn.Sequential(
            nn.LayerNorm(store.img_dim),
            nn.Linear(store.img_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )
        self.base_proj = nn.Sequential(
            nn.LayerNorm(store.base_dim),
            nn.Linear(store.base_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        self.tag_emb = nn.Embedding(store.num_tags, tag_emb_dim, padding_idx=0)
        self.likes_emb = nn.Embedding(store.likes_cardinality, side_emb_dim)
        self.views_emb = nn.Embedding(store.views_cardinality, side_emb_dim)
        meta_in = tag_emb_dim + 2 * side_emb_dim
        self.meta_proj = nn.Sequential(
            nn.Linear(meta_in, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        self.gate = nn.Sequential(
            nn.Linear(output_dim * 4, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, 4),
        )
        self.fuse_head = nn.Sequential(
            nn.Linear(output_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )
        self.out_norm = nn.LayerNorm(output_dim)

    def encode_unique(
        self, item_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        txt_h = self.txt_proj(self.txt_table[item_ids])
        img_h = self.img_proj(self.img_table[item_ids])
        base_h = self.base_proj(self.base_table[item_ids])

        tags = self.tags_table[item_ids]
        tag_vecs = self.tag_emb(tags)
        tag_mask = (tags > 0).unsqueeze(-1).float()
        tag_mean = (tag_vecs * tag_mask).sum(dim=1) / tag_mask.sum(dim=1).clamp(min=1.0)

        likes_v = self.likes_emb(self.likes_table[item_ids])
        views_v = self.views_emb(self.views_table[item_ids])
        meta_h = self.meta_proj(torch.cat([tag_mean, likes_v, views_v], dim=-1))

        cat_h = torch.cat([txt_h, img_h, base_h, meta_h], dim=-1)
        weights = torch.softmax(self.gate(cat_h), dim=-1)  # (U, 4)
        gated = (
            weights[:, 0:1] * txt_h
            + weights[:, 1:2] * img_h
            + weights[:, 2:3] * base_h
            + weights[:, 3:4] * meta_h
        )
        fused = gated + self.fuse_head(cat_h)
        if self.use_collab_residual and self.collab_emb is not None and self.collab_drop is not None:
            fused = fused + self.collab_scale * self.collab_drop(self.collab_emb(item_ids))
        fused = self.out_norm(fused)
        fused = F.normalize(fused.float(), p=2, dim=-1, eps=1e-6).to(txt_h.dtype)

        valid = (item_ids > 0).unsqueeze(-1).to(fused.dtype)
        return fused * valid, txt_h * valid, img_h * valid


class Task1AlignmentModel(nn.Module):
    """Disjoint Task 1 Causal Multi-Position SASRec Contrastive Alignment Model."""

    def __init__(
        self,
        store: Task1MultimodalStore,
        output_dim: int = 128,
        hidden_dim: int = 256,
        max_ctx_len: int = 32,
        n_layers: int = 2,
        n_heads: int = 4,
        temperature: float = 0.07,
        cross_modal_weight: float = 0.1,
        max_causal_positions: int = 2048,
        dropout: float = 0.15,
        use_collab_residual: bool = False,
        collab_dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.item_encoder = MultimodalItemEncoder(
            store=store,
            output_dim=output_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            use_collab_residual=use_collab_residual,
            collab_dropout=collab_dropout,
        )
        self.pos_emb = nn.Embedding(max_ctx_len, output_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=output_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.seq_encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.seq_norm = nn.LayerNorm(output_dim)
        self.temperature = float(temperature)
        self.cross_modal_weight = float(cross_modal_weight)
        self.max_causal_positions = int(max_causal_positions)

    def _cross_modal_loss(
        self, uniq_ids: torch.Tensor, uniq_txt: torch.Tensor, uniq_img: torch.Tensor
    ) -> torch.Tensor:
        if self.cross_modal_weight <= 0.0:
            return torch.tensor(0.0, device=uniq_ids.device)
        non_pad = uniq_ids > 0
        u_txt = F.normalize(uniq_txt[non_pad].float(), p=2, dim=-1, eps=1e-6)
        u_img = F.normalize(uniq_img[non_pad].float(), p=2, dim=-1, eps=1e-6)
        if u_txt.size(0) > 512:
            perm = torch.randperm(u_txt.size(0), device=uniq_ids.device)[:512]
            u_txt = u_txt[perm]
            u_img = u_img[perm]
        if u_txt.size(0) < 2:
            return torch.tensor(0.0, device=uniq_ids.device)
        cm_logits = torch.matmul(u_txt, u_img.T) / self.temperature
        cm_labels = torch.arange(u_txt.size(0), device=uniq_ids.device)
        return 0.5 * (F.cross_entropy(cm_logits, cm_labels) + F.cross_entropy(cm_logits.T, cm_labels))

    def forward_causal(
        self,
        input_seq: torch.Tensor,
        target_seq: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Causal multi-position InfoNCE across all valid next-item transitions in the batch."""
        bsz, seq_len = input_seq.shape
        device = input_seq.device

        flat_all = torch.cat([input_seq.reshape(-1), target_seq.reshape(-1)], dim=0)
        uniq_ids, inv_idx = torch.unique(flat_all, return_inverse=True)
        uniq_emb, uniq_txt, uniq_img = self.item_encoder.encode_unique(uniq_ids)

        all_emb = uniq_emb[inv_idx]
        inp_emb = all_emb[: bsz * seq_len].view(bsz, seq_len, -1)
        tgt_emb = all_emb[bsz * seq_len :].view(bsz, seq_len, -1)

        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        inp_mask = input_seq > 0
        mask_f = inp_mask.unsqueeze(-1).to(inp_emb.dtype)
        seq_in = (inp_emb + self.pos_emb(positions)) * mask_f

        # Strict causal mask (upper-triangular True = blocked)
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1
        )
        key_pad_mask = ~inp_mask
        has_any = inp_mask.any(dim=1)
        if not bool(has_any.all()):
            key_pad_mask = key_pad_mask.clone()
            key_pad_mask[~has_any, 0] = False

        seq_out = self.seq_norm(
            self.seq_encoder(seq_in, mask=causal_mask, src_key_padding_mask=key_pad_mask)
        )

        # Gather all valid (state_t -> target_{t+1}) pairs, subsample up to max_causal_positions
        flat_valid = valid_mask.reshape(-1)
        u_states = seq_out.reshape(-1, seq_out.size(-1))[flat_valid]
        t_vecs = tgt_emb.reshape(-1, tgt_emb.size(-1))[flat_valid]
        t_ids = target_seq.reshape(-1)[flat_valid]

        n_pos = u_states.size(0)
        if n_pos > self.max_causal_positions:
            perm = torch.randperm(n_pos, device=device)[: self.max_causal_positions]
            u_states = u_states[perm]
            t_vecs = t_vecs[perm]
            t_ids = t_ids[perm]
            n_pos = self.max_causal_positions

        u_f = F.normalize(u_states.float(), p=2, dim=-1, eps=1e-6)
        t_f = t_vecs.float()

        logits = torch.matmul(u_f, t_f.T) / self.temperature  # (N_pos, N_pos)
        same_item = t_ids.unsqueeze(1) == t_ids.unsqueeze(0)
        diag = torch.eye(n_pos, dtype=torch.bool, device=device)
        logits = logits.masked_fill(same_item & (~diag), -1e4)

        labels = torch.arange(n_pos, device=device)
        seq_loss = F.cross_entropy(logits, labels)
        cm_loss = self._cross_modal_loss(uniq_ids, uniq_txt, uniq_img)
        return {
            "loss": seq_loss + self.cross_modal_weight * cm_loss,
            "seq_loss": seq_loss.detach(),
            "cm_loss": cm_loss.detach(),
        }

    def forward(
        self,
        ctx_seq: torch.Tensor,
        ctx_mask: torch.Tensor,
        target_item: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Single-target causal evaluation/training forward (used for val Recall@10 & MRR)."""
        bsz, seq_len = ctx_seq.shape
        device = ctx_seq.device

        flat_all = torch.cat([ctx_seq.reshape(-1), target_item.reshape(-1)], dim=0)
        uniq_ids, inv_idx = torch.unique(flat_all, return_inverse=True)
        uniq_emb, uniq_txt, uniq_img = self.item_encoder.encode_unique(uniq_ids)

        all_emb = uniq_emb[inv_idx]
        ctx_emb = all_emb[: bsz * seq_len].view(bsz, seq_len, -1)
        tgt_emb = all_emb[bsz * seq_len :]

        positions = torch.arange(seq_len, device=device).unsqueeze(0)
        mask_f = ctx_mask.unsqueeze(-1).to(ctx_emb.dtype)
        seq_in = (ctx_emb + self.pos_emb(positions)) * mask_f

        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1
        )
        has_any = ctx_mask.any(dim=1)
        key_pad_mask = ~ctx_mask
        if not bool(has_any.all()):
            key_pad_mask = key_pad_mask.clone()
            key_pad_mask[~has_any, -1] = False

        seq_out = self.seq_norm(
            self.seq_encoder(seq_in, mask=causal_mask, src_key_padding_mask=key_pad_mask)
        )
        seq_out = seq_out * mask_f

        user_vec = F.normalize(seq_out[:, -1, :].float(), p=2, dim=-1, eps=1e-6)
        tgt_f = tgt_emb.float()

        logits = torch.matmul(user_vec, tgt_f.T) / self.temperature
        same_item = target_item.unsqueeze(1) == target_item.unsqueeze(0)
        diag = torch.eye(bsz, dtype=torch.bool, device=device)
        logits = logits.masked_fill(same_item & (~diag), -1e4)

        labels = torch.arange(bsz, device=device)
        seq_loss = F.cross_entropy(logits, labels)
        cm_loss = self._cross_modal_loss(uniq_ids, uniq_txt, uniq_img)
        return {
            "loss": seq_loss + self.cross_modal_weight * cm_loss,
            "seq_loss": seq_loss.detach(),
            "cm_loss": cm_loss.detach(),
            "logits": logits.detach(),
        }
