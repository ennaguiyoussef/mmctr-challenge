from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn


class TargetAttention(nn.Module):
    """DIN local activation unit over user behavior history and candidate item."""

    def __init__(
        self,
        embed_dim: int,
        hidden_dims: List[int] = (80, 40),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = embed_dim * 4  # [query, key, query - key, query * key]
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.PReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            query: (B, D) target item embedding
            keys:  (B, L, D) historical item embeddings
            mask:  (B, L) boolean mask (True for valid history items)
        Returns:
            (B, D) attention-pooled user interest representation
        """
        seq_len = keys.size(1)
        q_exp = query.unsqueeze(1).expand(-1, seq_len, -1)
        att_in = torch.cat([q_exp, keys, q_exp - keys, q_exp * keys], dim=-1)
        scores = self.mlp(att_in).squeeze(-1)  # (B, L)

        # Mask padding positions before softmax; handle all-padding rows safely
        scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=-1)
        weights = weights * mask.float()
        return torch.bmm(weights.unsqueeze(1), keys).squeeze(1)


class DINModel(nn.Module):
    """Deep Interest Network (DIN) baseline for Task 2 CTR prediction."""

    def __init__(
        self,
        pretrained_item_emb: np.ndarray,
        freeze_item_emb: bool = True,
        use_emb_proj: bool = True,
        proj_dim: int = 128,
        attention_hidden_dims: Optional[List[int]] = None,
        mlp_hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.2,
        use_batch_norm: bool = True,
        likes_cardinality: int = 0,
        views_cardinality: int = 0,
        side_emb_dim: int = 16,
    ) -> None:
        super().__init__()
        attention_hidden_dims = attention_hidden_dims or [80, 40]
        mlp_hidden_dims = mlp_hidden_dims or [256, 128, 64]

        emb_tensor = torch.as_tensor(pretrained_item_emb, dtype=torch.float32)
        raw_dim = emb_tensor.shape[1]
        self.item_embedding = nn.Embedding.from_pretrained(
            emb_tensor,
            freeze=freeze_item_emb,
            padding_idx=0,
        )

        if use_emb_proj:
            self.emb_proj = nn.Sequential(
                nn.Linear(raw_dim, proj_dim),
                nn.LayerNorm(proj_dim),
            )
            work_dim = proj_dim
        else:
            self.emb_proj = nn.Identity()
            work_dim = raw_dim

        self.target_attention = TargetAttention(
            embed_dim=work_dim,
            hidden_dims=attention_hidden_dims,
            dropout=dropout,
        )

        side_total_dim = 0
        self.likes_emb = None
        if likes_cardinality > 0:
            self.likes_emb = nn.Embedding(likes_cardinality, side_emb_dim)
            side_total_dim += side_emb_dim

        self.views_emb = None
        if views_cardinality > 0:
            self.views_emb = nn.Embedding(views_cardinality, side_emb_dim)
            side_total_dim += side_emb_dim

        # Concatenate: [target_emb, interest_emb, mean_seq_emb, target * interest, side_embs]
        mlp_in_dim = work_dim * 4 + side_total_dim
        mlp_layers: List[nn.Module] = []
        for h_dim in mlp_hidden_dims:
            mlp_layers.append(nn.Linear(mlp_in_dim, h_dim))
            if use_batch_norm:
                mlp_layers.append(nn.BatchNorm1d(h_dim))
            mlp_layers.append(nn.PReLU())
            if dropout > 0.0:
                mlp_layers.append(nn.Dropout(dropout))
            mlp_in_dim = h_dim
        mlp_layers.append(nn.Linear(mlp_in_dim, 1))
        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        target_emb = self.emb_proj(self.item_embedding(batch["target_item"]))
        seq_emb = self.emb_proj(self.item_embedding(batch["item_seq"]))
        seq_mask = batch["seq_mask"]

        interest_emb = self.target_attention(target_emb, seq_emb, seq_mask)

        # Mean-pooled history representation
        mask_f = seq_mask.unsqueeze(-1).float()
        seq_len = mask_f.sum(dim=1).clamp(min=1.0)
        mean_seq_emb = (seq_emb * mask_f).sum(dim=1) / seq_len

        features = [target_emb, interest_emb, mean_seq_emb, target_emb * interest_emb]

        if self.likes_emb is not None and "likes_level" in batch:
            likes_idx = batch["likes_level"].clamp(0, self.likes_emb.num_embeddings - 1)
            features.append(self.likes_emb(likes_idx))
        if self.views_emb is not None and "views_level" in batch:
            views_idx = batch["views_level"].clamp(0, self.views_emb.num_embeddings - 1)
            features.append(self.views_emb(views_idx))

        logits = self.mlp(torch.cat(features, dim=-1)).squeeze(-1)
        return logits
