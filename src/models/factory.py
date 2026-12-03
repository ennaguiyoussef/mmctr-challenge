from typing import Any, Dict, Optional

import numpy as np
import torch.nn as nn

from src.models.bst_dcn import BSTTransformerDINDCN
from src.models.din import DINModel
from src.models.transformer_din_dcn import TransformerDINDCN


def build_model(
    model_cfg: Dict[str, Any],
    pretrained_item_emb: np.ndarray,
    metadata: Dict[str, Any],
    item_tags_table: Optional[np.ndarray] = None,
    item_likes_table: Optional[np.ndarray] = None,
    item_views_table: Optional[np.ndarray] = None,
    item_freq_table: Optional[np.ndarray] = None,
    item_ctr_table: Optional[np.ndarray] = None,
    item_first_ts_table: Optional[np.ndarray] = None,
    item_mean_ts_table: Optional[np.ndarray] = None,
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

    if name == "transformer_din_dcn":
        return TransformerDINDCN(
            pretrained_item_emb=pretrained_item_emb,
            item_tags_table=item_tags_table,
            num_tags=metadata.get("num_tags", 0),
            freeze_item_emb=model_cfg.get("freeze_item_emb", True),
            proj_dim=model_cfg.get("proj_dim", 128),
            id_emb_dim=model_cfg.get("id_emb_dim", 64),
            tag_emb_dim=model_cfg.get("tag_emb_dim", 32),
            d_model=model_cfg.get("d_model", 128),
            max_seq_len=metadata.get("max_seq_len", 64),
            transformer_layers=model_cfg.get("transformer_layers", 2),
            transformer_heads=model_cfg.get("transformer_heads", 4),
            transformer_ffn_dim=model_cfg.get("transformer_ffn_dim", 256),
            dcn_cross_layers=model_cfg.get("dcn_cross_layers", 3),
            dcn_rank=model_cfg.get("dcn_rank", 64),
            mlp_hidden_dims=model_cfg.get("mlp_hidden_dims", [512, 256, 128]),
            dropout=model_cfg.get("dropout", 0.2),
            id_dropout=model_cfg.get("id_dropout", 0.15),
            likes_cardinality=metadata.get("likes_cardinality", 0),
            views_cardinality=metadata.get("views_cardinality", 0),
            side_emb_dim=model_cfg.get("side_emb_dim", 16),
            has_time_buckets=metadata.get("has_time_buckets", True),
            num_time_buckets=metadata.get("num_time_buckets", 33),
        )

    if name == "bst_din_dcn":
        return BSTTransformerDINDCN(
            pretrained_item_emb=pretrained_item_emb,
            item_tags_table=item_tags_table,
            item_likes_table=item_likes_table,
            item_views_table=item_views_table,
            item_freq_table=item_freq_table,
            item_ctr_table=item_ctr_table,
            item_first_ts_table=item_first_ts_table,
            item_mean_ts_table=item_mean_ts_table,
            num_tags=metadata.get("num_tags", 0),
            item_likes_cardinality=metadata.get("item_likes_cardinality", 0),
            item_views_cardinality=metadata.get("item_views_cardinality", 0),
            freeze_item_emb=model_cfg.get("freeze_item_emb", True),
            proj_dim=model_cfg.get("proj_dim", 128),
            id_emb_dim=model_cfg.get("id_emb_dim", 64),
            tag_emb_dim=model_cfg.get("tag_emb_dim", 24),
            item_pop_emb_dim=model_cfg.get("item_pop_emb_dim", 8),
            d_model=model_cfg.get("d_model", 128),
            max_seq_len=metadata.get("max_seq_len", 64),
            transformer_layers=model_cfg.get("transformer_layers", 2),
            transformer_heads=model_cfg.get("transformer_heads", 4),
            transformer_ffn_dim=model_cfg.get("transformer_ffn_dim", 256),
            dcn_cross_layers=model_cfg.get("dcn_cross_layers", 4),
            dcn_rank=model_cfg.get("dcn_rank", 96),
            mlp_hidden_dims=model_cfg.get("mlp_hidden_dims", [512, 256, 128]),
            dropout=model_cfg.get("dropout", 0.25),
            id_dropout=model_cfg.get("id_dropout", 0.30),
            id_token_mask_prob=model_cfg.get("id_token_mask_prob", 0.0),
            likes_cardinality=metadata.get("likes_cardinality", 0),
            views_cardinality=metadata.get("views_cardinality", 0),
            side_emb_dim=model_cfg.get("side_emb_dim", 16),
            has_time_buckets=metadata.get("has_time_buckets", True),
            num_time_buckets=metadata.get("num_time_buckets", 33),
            has_temporal_context=metadata.get("has_temporal_context", True),
            use_v4_enhancements=model_cfg.get("use_v4_enhancements", False),
            use_v5_freshness_ctr=model_cfg.get("use_v5_freshness_ctr", False),
        )

    raise ValueError(
        f"Unsupported model name: '{name}'. Available: ['din', 'transformer_din_dcn', 'bst_din_dcn']."
    )
