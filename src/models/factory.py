from typing import Any, Dict

import numpy as np
import torch.nn as nn

from src.models.din import DINModel


def build_model(
    model_cfg: Dict[str, Any],
    pretrained_item_emb: np.ndarray,
    metadata: Dict[str, Any],
) -> nn.Module:
    """Instantiate a single Task 2 CTR neural network from config."""
    name = model_cfg.get("name", "din").lower()

    if name == "din":
        return DINModel(
            pretrained_item_emb=pretrained_item_emb,
            freeze_item_emb=model_cfg.get("freeze_item_emb", True),
            use_emb_proj=model_cfg.get("use_emb_proj", True),
            proj_dim=model_cfg.get("proj_dim", 128),
            attention_hidden_dims=model_cfg.get("attention_hidden_dims", [80, 40]),
            mlp_hidden_dims=model_cfg.get("mlp_hidden_dims", [256, 128, 64]),
            dropout=model_cfg.get("dropout", 0.2),
            use_batch_norm=model_cfg.get("use_batch_norm", True),
            likes_cardinality=metadata.get("likes_cardinality", 0),
            views_cardinality=metadata.get("views_cardinality", 0),
            side_emb_dim=model_cfg.get("side_emb_dim", 16),
        )

    raise ValueError(f"Unsupported model name: '{name}'. Available in Phase 1: ['din'].")
