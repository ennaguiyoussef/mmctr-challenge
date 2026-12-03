from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.task1_loader import Task1MultimodalStore


class MultimodalItemEncoder(nn.Module):
    """Gated multimodal encoder mapping (BERT, CLIPRN50, tags, likes, views) -> L2-norm 128-d."""

    def __init__(
        self,
        store: Task1MultimodalStore,
        output_dim: int = 128,
        hidden_dim: int = 256,
        tag_emb_dim: int = 32,
        side_emb_dim: int = 16,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.output_dim = output_dim

        # Store raw frozen multimodal features as non-trainable buffers (transferred to GPU once)
        self.register_buffer("txt_table", torch.from_numpy(store.txt_emb), persistent=False)
        self.register_buffer("img_table", torch.from_numpy(store.img_emb), persistent=False)
        self.register_buffer("tags_table", torch.from_numpy(store.item_tags).long(), persistent=False)
        self.register_buffer("likes_table", torch.from_numpy(store.likes_level).long(), persistent=False)
        self.register_buffer("views_table", torch.from_numpy(store.views_level).long(), persistent=False)

        # Text modality tower (768 -> 128)
        self.txt_proj = nn.Sequential(
            nn.LayerNorm(store.txt_dim),
            nn.Linear(store.txt_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        # Image modality tower (1024 -> 128)
        self.img_proj = nn.Sequential(
            nn.LayerNorm(store.img_dim),
            nn.Linear(store.img_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

        # Metadata tower (tags + likes_level + views_level -> 128)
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

        # Modality-aware attention gate over [txt, img, meta]
        self.gate = nn.Sequential(
            nn.Linear(output_dim * 3, output_dim),
            nn.GELU(),
            nn.Linear(output_dim, 3),
        )

        # Final fusion residual head
        self.fuse_head = nn.Sequential(
            nn.Linear(output_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )
        self.out_norm = nn.LayerNorm(output_dim)

    def encode_unique(
        self, item_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode 1D tensor of item indices -> (fused_128d, txt_128d, img_128d)."""
        txt_h = self.txt_proj(self.txt_table[item_ids])
        img_h = self.img_proj(self.img_table[item_ids])

        tags = self.tags_table[item_ids]  # (U, T)
        tag_vecs = self.tag_emb(tags)
        tag_mask = (tags > 0).unsqueeze(-1).float()
        tag_mean = (tag_vecs * tag_mask).sum(dim=1) / tag_mask.sum(dim=1).clamp(min=1.0)

        likes_v = self.likes_emb(self.likes_table[item_ids])
        views_v = self.views_emb(self.views_table[item_ids])
        meta_h = self.meta_proj(torch.cat([tag_mean, likes_v, views_v], dim=-1))

        cat_h = torch.cat([txt_h, img_h, meta_h], dim=-1)
        weights = torch.softmax(self.gate(cat_h), dim=-1)  # (U, 3)
        gated = (
            weights[:, 0:1] * txt_h
            + weights[:, 1:2] * img_h
            + weights[:, 2:3] * meta_h
        )
        fused = self.out_norm(gated + self.fuse_head(cat_h))
        fused = F.normalize(fused.float(), p=2, dim=-1, eps=1e-6).to(txt_h.dtype)

        # Zero out padding index 0 explicitly
        valid = (item_ids > 0).unsqueeze(-1).to(fused.dtype)
        return fused * valid, txt_h * valid, img_h * valid


class Task1AlignmentModel(nn.Module):
    """Disjoint Task 1 sequential contrastive model aligning multimodal item embeddings."""

    def __init__(
        self,
        store: Task1MultimodalStore,
        output_dim: int = 128,
        hidden_dim: int = 256,
        max_ctx_len: int = 32,
        n_layers: int = 1,
        n_heads: int = 4,
        temperature: float = 0.07,
        cross_modal_weight: float = 0.1,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.item_encoder = MultimodalItemEncoder(
            store=store,
            output_dim=output_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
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

    def forward(
        self,
        ctx_seq: torch.Tensor,
        ctx_mask: torch.Tensor,
        target_item: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        bsz, seq_len = ctx_seq.shape

        # Encode ONLY unique item IDs in the batch (~5x faster & 5x less VRAM)
        flat_all = torch.cat([ctx_seq.reshape(-1), target_item.reshape(-1)], dim=0)
        uniq_ids, inv_idx = torch.unique(flat_all, return_inverse=True)
        uniq_emb, uniq_txt, uniq_img = self.item_encoder.encode_unique(uniq_ids)

        all_emb = uniq_emb[inv_idx]
        ctx_emb = all_emb[: bsz * seq_len].view(bsz, seq_len, -1)
        tgt_emb = all_emb[bsz * seq_len :]  # (B, D), L2-normalized

        positions = torch.arange(seq_len, device=ctx_seq.device).unsqueeze(0)
        mask_f = ctx_mask.unsqueeze(-1).to(ctx_emb.dtype)
        seq_in = (ctx_emb + self.pos_emb(positions)) * mask_f

        has_any = ctx_mask.any(dim=1)
        key_pad_mask = ~ctx_mask
        if not bool(has_any.all()):
            key_pad_mask = key_pad_mask.clone()
            key_pad_mask[~has_any, -1] = False

        seq_out = self.seq_norm(self.seq_encoder(seq_in, src_key_padding_mask=key_pad_mask))
        seq_out = seq_out * mask_f

        # Combine last valid state + mean context state for strong user intent vector
        last_state = seq_out[:, -1, :]
        mean_state = seq_out.sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        user_vec = F.normalize((last_state + mean_state).float(), p=2, dim=-1, eps=1e-6)
        tgt_f = tgt_emb.float()

        # In-batch InfoNCE loss (mask false negatives sharing the same target_item ID)
        logits = torch.matmul(user_vec, tgt_f.T) / self.temperature  # (B, B)
        same_item = target_item.unsqueeze(1) == target_item.unsqueeze(0)
        diag = torch.eye(bsz, dtype=torch.bool, device=ctx_seq.device)
        false_neg_mask = same_item & (~diag)
        logits = logits.masked_fill(false_neg_mask, -1e4)

        labels = torch.arange(bsz, device=ctx_seq.device)
        seq_loss = F.cross_entropy(logits, labels)

        # Cross-modal alignment auxiliary loss on unique non-pad items (sampled up to 512)
        cm_loss = torch.tensor(0.0, device=ctx_seq.device)
        if self.cross_modal_weight > 0.0:
            non_pad = uniq_ids > 0
            u_txt = F.normalize(uniq_txt[non_pad].float(), p=2, dim=-1, eps=1e-6)
            u_img = F.normalize(uniq_img[non_pad].float(), p=2, dim=-1, eps=1e-6)
            if u_txt.size(0) > 512:
                perm = torch.randperm(u_txt.size(0), device=ctx_seq.device)[:512]
                u_txt = u_txt[perm]
                u_img = u_img[perm]
            if u_txt.size(0) >= 2:
                cm_logits = torch.matmul(u_txt, u_img.T) / self.temperature
                cm_labels = torch.arange(u_txt.size(0), device=ctx_seq.device)
                cm_loss = 0.5 * (
                    F.cross_entropy(cm_logits, cm_labels)
                    + F.cross_entropy(cm_logits.T, cm_labels)
                )

        total_loss = seq_loss + self.cross_modal_weight * cm_loss
        return {
            "loss": total_loss,
            "seq_loss": seq_loss.detach(),
            "cm_loss": cm_loss.detach(),
            "logits": logits.detach(),
        }
