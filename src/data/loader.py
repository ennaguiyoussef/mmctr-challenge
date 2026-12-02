from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import polars as pl


@dataclass
class ItemEmbeddingStore:
    """Contiguous item embedding table where index 0 is reserved for PAD/OOV."""

    sorted_item_ids: np.ndarray  # shape: (N,), int64, sorted ascending (excludes 0)
    embeddings: np.ndarray  # shape: (N + 1, D), float32; row 0 is zeros

    @property
    def num_items(self) -> int:
        return int(self.sorted_item_ids.shape[0])

    @property
    def emb_dim(self) -> int:
        return int(self.embeddings.shape[1])

    def map_ids(self, raw_ids: np.ndarray) -> np.ndarray:
        """Map raw item IDs to 1-based contiguous indices (0 for PAD/OOV)."""
        raw = np.asarray(raw_ids, dtype=np.int64)
        orig_shape = raw.shape
        flat = raw.ravel()

        pos = np.searchsorted(self.sorted_item_ids, flat)
        in_bounds = pos < len(self.sorted_item_ids)
        safe_pos = np.where(in_bounds, pos, 0)
        matched = in_bounds & (self.sorted_item_ids[safe_pos] == flat)
        mapped = np.where(matched, safe_pos + 1, 0).astype(np.int32)
        return mapped.reshape(orig_shape)


@dataclass
class SplitArrays:
    """Compact numpy arrays for a train/valid/test split (Colab RAM-friendly)."""

    target_item: np.ndarray  # (M,), int32
    item_seq: np.ndarray  # (M, max_seq_len), int32 (0 = PAD)
    likes_level: Optional[np.ndarray] = None  # (M,), int32
    views_level: Optional[np.ndarray] = None  # (M,), int32
    labels: Optional[np.ndarray] = None  # (M,), float32
    row_ids: Optional[np.ndarray] = None  # (M,), int64


def load_item_embeddings(
    emb_path: str | Path,
    item_id_col: str = "item_id",
    emb_col: str = "item_emb_d128",
) -> ItemEmbeddingStore:
    """Load 128-d item embeddings from a Parquet file into a contiguous float32 matrix."""
    emb_path = Path(emb_path)
    df = pl.read_parquet(emb_path)

    if item_id_col not in df.columns or emb_col not in df.columns:
        raise KeyError(
            f"Expected columns '{item_id_col}' and '{emb_col}' in {emb_path.name}. "
            f"Found: {df.columns}"
        )

    # Exclude item_id == 0 so index 0 is strictly reserved for PAD/OOV
    df = (
        df.select([item_id_col, emb_col])
        .filter(pl.col(item_id_col) != 0)
        .sort(item_id_col)
    )
    sorted_item_ids = df[item_id_col].to_numpy().astype(np.int64, copy=False)

    emb_series = df[emb_col]
    if isinstance(emb_series.dtype, pl.Array):
        raw_embs = emb_series.to_numpy().astype(np.float32, copy=False)
    else:
        raw_embs = np.stack(emb_series.to_list()).astype(np.float32, copy=False)

    if raw_embs.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got shape {raw_embs.shape}")

    pad_row = np.zeros((1, raw_embs.shape[1]), dtype=np.float32)
    embeddings = np.vstack([pad_row, raw_embs])
    return ItemEmbeddingStore(sorted_item_ids=sorted_item_ids, embeddings=embeddings)


def _extract_and_map_sequences(
    series: pl.Series,
    emb_store: ItemEmbeddingStore,
    max_seq_len: int,
    chunk_size: int = 500_000,
) -> np.ndarray:
    """Vectorized chunked conversion of Polars List/Array sequences to mapped int32 matrix.

    Keeps the most recent `max_seq_len` items, right-pads with 0, and maps IDs per chunk
    to keep peak Colab RAM low even for 6M+ rows.
    """
    n_rows = len(series)
    out = np.zeros((n_rows, max_seq_len), dtype=np.int32)

    if isinstance(series.dtype, pl.Array):
        for start in range(0, n_rows, chunk_size):
            end = min(start + chunk_size, n_rows)
            arr = series.slice(start, end - start).to_numpy()
            seq_len = arr.shape[1]
            if seq_len > max_seq_len:
                arr = arr[:, -max_seq_len:]
                out[start:end, :] = emb_store.map_ids(arr)
            elif seq_len < max_seq_len:
                out[start:end, :seq_len] = emb_store.map_ids(arr)
            else:
                out[start:end, :] = emb_store.map_ids(arr)
        return out

    # Polars List(Int64): vectorized Rust padding/truncation per chunk (no Python row loop)
    pad_lit = pl.lit([0] * max_seq_len, dtype=pl.List(pl.Int64))
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        chunk = series.slice(start, end - start)
        arr = (
            pl.DataFrame({"s": chunk})
            .select(
                pl.concat_list(
                    [
                        pl.col("s").cast(pl.List(pl.Int64)).fill_null([]).list.tail(max_seq_len),
                        pad_lit,
                    ]
                )
                .list.head(max_seq_len)
                .list.to_array(max_seq_len)
            )
            .to_series()
            .to_numpy()
        )
        out[start:end, :] = emb_store.map_ids(arr)

    return out


def load_split_arrays(
    split_path: str | Path,
    emb_store: ItemEmbeddingStore,
    columns_cfg: Dict[str, str],
    max_seq_len: int = 64,
    use_side_features: bool = True,
    is_test: bool = False,
) -> SplitArrays:
    """Load a train/valid/test Parquet file into compact numpy arrays."""
    split_path = Path(split_path)
    schema = pl.read_parquet_schema(split_path)
    available = set(schema.keys())

    item_col = columns_cfg["item_id"]
    seq_col = columns_cfg["item_seq"]
    label_col = columns_cfg["label"]
    id_col = columns_cfg["id"]
    likes_col = columns_cfg.get("likes_level", "likes_level")
    views_col = columns_cfg.get("views_level", "views_level")

    required = [item_col, seq_col]
    if not is_test:
        required.append(label_col)
    missing = [c for c in required if c not in available]
    if missing:
        raise KeyError(
            f"Missing required columns {missing} in {split_path.name}. "
            f"Available: {sorted(available)}"
        )

    cols_to_read = list(required)
    if is_test and id_col in available:
        cols_to_read.append(id_col)
    if use_side_features:
        if likes_col in available:
            cols_to_read.append(likes_col)
        if views_col in available:
            cols_to_read.append(views_col)

    df = pl.read_parquet(split_path, columns=cols_to_read)

    raw_target = df[item_col].to_numpy().astype(np.int64, copy=False)
    target_item = emb_store.map_ids(raw_target)

    item_seq = _extract_and_map_sequences(
        df[seq_col],
        emb_store=emb_store,
        max_seq_len=max_seq_len,
    )

    likes_level = None
    views_level = None
    if use_side_features:
        if likes_col in df.columns:
            likes_level = np.clip(df[likes_col].fill_null(0).to_numpy(), 0, None).astype(np.int32)
        if views_col in df.columns:
            views_level = np.clip(df[views_col].fill_null(0).to_numpy(), 0, None).astype(np.int32)

    labels = None
    if not is_test:
        labels = df[label_col].to_numpy().astype(np.float32, copy=False)

    row_ids = None
    if is_test:
        if id_col in df.columns:
            row_ids = df[id_col].to_numpy()
        else:
            row_ids = np.arange(len(df), dtype=np.int64)

    return SplitArrays(
        target_item=target_item,
        item_seq=item_seq,
        likes_level=likes_level,
        views_level=views_level,
        labels=labels,
        row_ids=row_ids,
    )


def infer_side_feature_cardinalities(
    train_split: SplitArrays,
    valid_split: Optional[SplitArrays] = None,
) -> Dict[str, Any]:
    """Compute embedding table sizes for optional discrete side features."""
    meta: Dict[str, Any] = {"likes_cardinality": 0, "views_cardinality": 0}
    if train_split.likes_level is not None:
        max_likes = int(train_split.likes_level.max())
        if valid_split is not None and valid_split.likes_level is not None:
            max_likes = max(max_likes, int(valid_split.likes_level.max()))
        meta["likes_cardinality"] = max_likes + 2
    if train_split.views_level is not None:
        max_views = int(train_split.views_level.max())
        if valid_split is not None and valid_split.views_level is not None:
            max_views = max(max_views, int(valid_split.views_level.max()))
        meta["views_cardinality"] = max_views + 2
    return meta
