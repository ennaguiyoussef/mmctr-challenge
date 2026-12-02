from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import polars as pl


@dataclass
class ItemEmbeddingStore:
    """Contiguous item table where index 0 is reserved for PAD/OOV."""

    sorted_item_ids: np.ndarray  # shape: (N,), int64, sorted ascending (excludes 0)
    embeddings: np.ndarray  # shape: (N + 1, D), float32; row 0 is zeros
    item_tags: Optional[np.ndarray] = None  # shape: (N + 1, T), int32; row 0 is zeros
    num_tags: int = 0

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
    item_seq: np.ndarray  # (M, max_seq_len), int32 (left-padded with 0)
    time_buckets: Optional[np.ndarray] = None  # (M, max_seq_len), uint8 (0 = PAD, 1..32 = log2 gap)
    likes_level: Optional[np.ndarray] = None  # (M,), int32
    views_level: Optional[np.ndarray] = None  # (M,), int32
    labels: Optional[np.ndarray] = None  # (M,), float32
    row_ids: Optional[np.ndarray] = None  # (M,), int64


def load_item_embeddings(
    emb_path: str | Path,
    item_id_col: str = "item_id",
    emb_col: str = "item_emb_d128",
    item_info_path: Optional[str | Path] = None,
    tags_col: str = "item_tags",
) -> ItemEmbeddingStore:
    """Load 128-d item embeddings (and optional item_tags) into contiguous matrices."""
    emb_path = Path(emb_path)
    df = pl.read_parquet(emb_path)

    if item_id_col not in df.columns or emb_col not in df.columns:
        raise KeyError(
            f"Expected columns '{item_id_col}' and '{emb_col}' in {emb_path.name}. "
            f"Found: {df.columns}"
        )

    # Exclude item_id == 0 so index 0 is strictly reserved for PAD/OOV
    cols = [item_id_col, emb_col]
    has_tags_in_emb = tags_col in df.columns
    if has_tags_in_emb:
        cols.append(tags_col)

    df = df.select(cols).filter(pl.col(item_id_col) != 0).sort(item_id_col)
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

    # Optionally load item_tags from emb_path or separate item_info_path
    item_tags: Optional[np.ndarray] = None
    num_tags = 0
    tags_df = None
    if has_tags_in_emb:
        tags_df = df.select([item_id_col, tags_col])
    elif item_info_path is not None and Path(item_info_path).exists():
        info_schema = pl.read_parquet_schema(item_info_path)
        if item_id_col in info_schema and tags_col in info_schema:
            tags_df = (
                pl.read_parquet(item_info_path, columns=[item_id_col, tags_col])
                .filter(pl.col(item_id_col) != 0)
            )

    if tags_df is not None:
        # Align tags to sorted_item_ids order
        base_ids = pl.DataFrame({item_id_col: sorted_item_ids})
        aligned = base_ids.join(tags_df, on=item_id_col, how="left")
        tag_series = aligned[tags_col]
        if isinstance(tag_series.dtype, pl.Array):
            raw_tags = np.nan_to_num(tag_series.to_numpy(), nan=0).astype(np.int32, copy=False)
        else:
            raw_tags = np.stack(
                [t if t is not None else [0] * 5 for t in tag_series.to_list()]
            ).astype(np.int32, copy=False)
        raw_tags = np.clip(raw_tags, 0, None)
        pad_tag = np.zeros((1, raw_tags.shape[1]), dtype=np.int32)
        item_tags = np.vstack([pad_tag, raw_tags])
        num_tags = int(item_tags.max()) + 1

    return ItemEmbeddingStore(
        sorted_item_ids=sorted_item_ids,
        embeddings=embeddings,
        item_tags=item_tags,
        num_tags=num_tags,
    )


def _extract_left_padded_chunk(
    chunk: pl.Series,
    max_seq_len: int,
) -> np.ndarray:
    """Convert a Polars List or Array chunk to a left-padded (B, max_seq_len) int64 array."""
    if isinstance(chunk.dtype, pl.Array):
        arr = chunk.to_numpy().astype(np.int64, copy=False)
        seq_len = arr.shape[1]
        if seq_len > max_seq_len:
            return arr[:, -max_seq_len:]
        if seq_len < max_seq_len:
            pad = np.zeros((arr.shape[0], max_seq_len - seq_len), dtype=np.int64)
            return np.hstack([pad, arr])
        return arr

    pad_lit = pl.lit([0] * max_seq_len, dtype=pl.List(pl.Int64))
    return (
        pl.DataFrame({"s": chunk})
        .select(
            pl.concat_list(
                [
                    pad_lit,
                    pl.col("s").cast(pl.List(pl.Int64)).fill_null([]).list.tail(max_seq_len),
                ]
            )
            .list.tail(max_seq_len)
            .list.to_array(max_seq_len)
        )
        .to_series()
        .to_numpy()
    )


def _extract_and_map_sequences(
    seq_series: pl.Series,
    emb_store: ItemEmbeddingStore,
    max_seq_len: int,
    ts_series: Optional[pl.Series] = None,
    target_ts: Optional[np.ndarray] = None,
    chunk_size: int = 500_000,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Vectorized chunked extraction of left-padded item_seq and uint8 time-gap buckets."""
    n_rows = len(seq_series)
    out_seq = np.zeros((n_rows, max_seq_len), dtype=np.int32)
    use_time = ts_series is not None and target_ts is not None
    out_tb = np.zeros((n_rows, max_seq_len), dtype=np.uint8) if use_time else None

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        raw_seq = _extract_left_padded_chunk(seq_series.slice(start, end - start), max_seq_len)
        mapped = emb_store.map_ids(raw_seq)
        out_seq[start:end, :] = mapped

        if use_time and out_tb is not None:
            raw_ts = _extract_left_padded_chunk(ts_series.slice(start, end - start), max_seq_len)
            t_cur = target_ts[start:end, None]
            delta = np.maximum(t_cur - raw_ts, 0).astype(np.float64)
            # Bucket 0 reserved for PAD; valid deltas mapped to 1..32 via log2(delta + 1)
            buckets = np.floor(np.log2(delta + 1.0)).astype(np.int32) + 1
            buckets = np.clip(buckets, 1, 32).astype(np.uint8)
            valid_mask = (mapped > 0) & (raw_ts > 0)
            out_tb[start:end, :] = np.where(valid_mask, buckets, 0)

    return out_seq, out_tb


def load_split_arrays(
    split_path: str | Path,
    emb_store: ItemEmbeddingStore,
    columns_cfg: Dict[str, str],
    max_seq_len: int = 64,
    use_side_features: bool = True,
    use_time_features: bool = True,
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
    ts_col = columns_cfg.get("timestamp", "timestamp")
    seq_ts_col = columns_cfg.get("item_seq_ts", "hist_seq_ts")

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
    has_time = use_time_features and (ts_col in available) and (seq_ts_col in available)
    if has_time:
        cols_to_read.extend([ts_col, seq_ts_col])

    df = pl.read_parquet(split_path, columns=cols_to_read)

    raw_target = df[item_col].to_numpy().astype(np.int64, copy=False)
    target_item = emb_store.map_ids(raw_target)

    target_ts = df[ts_col].fill_null(0).to_numpy().astype(np.int64, copy=False) if has_time else None
    ts_series = df[seq_ts_col] if has_time else None

    item_seq, time_buckets = _extract_and_map_sequences(
        df[seq_col],
        emb_store=emb_store,
        max_seq_len=max_seq_len,
        ts_series=ts_series,
        target_ts=target_ts,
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
        time_buckets=time_buckets,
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
    meta: Dict[str, Any] = {
        "likes_cardinality": 0,
        "views_cardinality": 0,
        "has_time_buckets": train_split.time_buckets is not None,
        "num_time_buckets": 33,  # 0=PAD, 1..32=log2 time gap buckets
    }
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
