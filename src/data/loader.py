from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import polars as pl


@dataclass
class ItemEmbeddingStore:
    """Contiguous item table where index 0 is reserved for PAD/OOV."""

    sorted_item_ids: np.ndarray  # shape: (N,), int64, sorted ascending (excludes 0)
    embeddings: np.ndarray  # shape: (N + 1, D), float32; row 0 is zeros
    item_tags: Optional[np.ndarray] = None  # shape: (N + 1, T), int32; row 0 is zeros
    item_likes: Optional[np.ndarray] = None  # shape: (N + 1,), int32; row 0 is 0
    item_views: Optional[np.ndarray] = None  # shape: (N + 1,), int32; row 0 is 0
    num_tags: int = 0
    item_likes_cardinality: int = 0
    item_views_cardinality: int = 0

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
    time_buckets: Optional[np.ndarray] = None  # (M, max_seq_len), uint8 (0 = PAD, 1..32 = log2 target-hist gap)
    inter_gap_buckets: Optional[np.ndarray] = None  # (M, max_seq_len), uint8 (0 = PAD, 1..32 = log2 hist[i]-hist[i-1])
    hour_of_day: Optional[np.ndarray] = None  # (M,), uint8 (0..23)
    day_of_week: Optional[np.ndarray] = None  # (M,), uint8 (0..6)
    week_bucket: Optional[np.ndarray] = None  # (M,), uint8 (0..47 calendar week)
    ts_norm: Optional[np.ndarray] = None  # (M,), float32 in [0, 1]
    session_span: Optional[np.ndarray] = None  # (M,), float32
    target_loo_ctr: Optional[np.ndarray] = None  # (M,), float32 leak-free LOO Bayesian item CTR
    likes_level: Optional[np.ndarray] = None  # (M,), int32
    views_level: Optional[np.ndarray] = None  # (M,), int32
    labels: Optional[np.ndarray] = None  # (M,), float32
    row_ids: Optional[np.ndarray] = None  # (M,), int64


def load_item_embeddings(
    emb_path: str | Path,
    item_id_col: str = "item_id",
    emb_col: str = "item_emb_d128",
    item_info_path: Optional[str | Path] = None,
    item_raw_feature_path: Optional[str | Path] = None,
    tags_col: str = "item_tags",
) -> ItemEmbeddingStore:
    """Load 128-d item embeddings + optional item_tags & item likes/views lookup tables."""
    emb_path = Path(emb_path)
    df = pl.read_parquet(emb_path)

    if item_id_col not in df.columns or emb_col not in df.columns:
        raise KeyError(
            f"Expected columns '{item_id_col}' and '{emb_col}' in {emb_path.name}. "
            f"Found: {df.columns}"
        )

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

    base_ids = pl.DataFrame({item_id_col: sorted_item_ids})

    # Load item_tags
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
        aligned = base_ids.join(tags_df, on=item_id_col, how="left")
        tag_series = aligned[tags_col]
        if isinstance(tag_series.dtype, pl.Array):
            raw_tags = np.nan_to_num(tag_series.to_numpy(), nan=0).astype(np.int32, copy=False)
        else:
            raw_tags = np.stack(
                [t if t is not None else [0] * 5 for t in tag_series.to_list()]
            ).astype(np.int32, copy=False)
        raw_tags = np.clip(raw_tags, 0, None)
        item_tags = np.vstack([np.zeros((1, raw_tags.shape[1]), dtype=np.int32), raw_tags])
        num_tags = int(item_tags.max()) + 1

    # Load per-item likes_level & views_level from item_raw_feature.parquet (for sequence items!)
    item_likes: Optional[np.ndarray] = None
    item_views: Optional[np.ndarray] = None
    item_likes_card = 0
    item_views_card = 0
    if item_raw_feature_path is not None and Path(item_raw_feature_path).exists():
        raw_schema = pl.read_parquet_schema(item_raw_feature_path)
        if item_id_col in raw_schema and "likes_level" in raw_schema and "views_level" in raw_schema:
            meta_df = (
                pl.read_parquet(
                    item_raw_feature_path,
                    columns=[item_id_col, "likes_level", "views_level"],
                )
                .filter(pl.col(item_id_col) != 0)
            )
            aligned_m = base_ids.join(meta_df, on=item_id_col, how="left")
            l_arr = np.clip(aligned_m["likes_level"].fill_null(0).to_numpy(), 0, None).astype(np.int32)
            v_arr = np.clip(aligned_m["views_level"].fill_null(0).to_numpy(), 0, None).astype(np.int32)
            item_likes = np.concatenate([[0], l_arr])
            item_views = np.concatenate([[0], v_arr])
            item_likes_card = int(item_likes.max()) + 2
            item_views_card = int(item_views.max()) + 2

    return ItemEmbeddingStore(
        sorted_item_ids=sorted_item_ids,
        embeddings=embeddings,
        item_tags=item_tags,
        item_likes=item_likes,
        item_views=item_views,
        num_tags=num_tags,
        item_likes_cardinality=item_likes_card,
        item_views_cardinality=item_views_card,
    )


def compute_train_item_freq(train_split: SplitArrays, num_items: int) -> np.ndarray:
    """Compute normalized log1p(train_count) per item index (0..num_items) strictly from train."""
    counts = np.bincount(train_split.target_item, minlength=num_items + 1).astype(np.float32)
    counts[0] = 0.0
    freq = np.log1p(counts) / 10.0
    return freq.astype(np.float32)


def compute_train_item_stats(
    train_split: SplitArrays,
    num_items: int,
    prior_weight: float = 20.0,
    prior_ctr: float = 0.2,
) -> Dict[str, np.ndarray]:
    """Compute leak-free item stats strictly from train.parquet + LOO target CTR for train rows."""
    n = num_items + 1
    items = train_split.target_item
    labels = train_split.labels
    assert labels is not None, "train_split must have labels"

    impr = np.bincount(items, minlength=n).astype(np.float64)
    clicks = np.bincount(items, weights=labels.astype(np.float64), minlength=n)

    item_freq = np.log1p(impr).astype(np.float32) / 10.0
    item_freq[0] = 0.0

    item_ctr = ((clicks + prior_weight * prior_ctr) / (impr + prior_weight)).astype(np.float32)
    item_ctr[0] = prior_ctr

    # Leave-One-Out Bayesian CTR on train rows (strictly zero target leakage!)
    loo_clicks = clicks[items] - labels.astype(np.float64)
    loo_impr = np.maximum(impr[items] - 1.0, 0.0)
    train_loo_ctr = ((loo_clicks + prior_weight * prior_ctr) / (loo_impr + prior_weight)).astype(np.float32)

    # Item first-seen & mean calendar timestamp (normalized in [0, 1]) for video freshness
    item_first_ts = np.full(n, 0.5, dtype=np.float32)
    item_mean_ts = np.full(n, 0.5, dtype=np.float32)
    if train_split.ts_norm is not None:
        ts = train_split.ts_norm.astype(np.float64)
        ts_sum = np.bincount(items, weights=ts, minlength=n)
        valid_i = impr > 0
        item_mean_ts[valid_i] = (ts_sum[valid_i] / impr[valid_i]).astype(np.float32)

        first_buf = np.full(n, np.inf, dtype=np.float64)
        np.minimum.at(first_buf, items, ts)
        item_first_ts[valid_i] = first_buf[valid_i].astype(np.float32)
        item_first_ts[0] = 0.5
        item_mean_ts[0] = 0.5

    return {
        "item_freq": item_freq,
        "item_ctr": item_ctr,
        "item_first_ts": item_first_ts,
        "item_mean_ts": item_mean_ts,
        "train_loo_ctr": train_loo_ctr,
    }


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
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Vectorized chunked extraction of left-padded item_seq, time_buckets, inter_gap_buckets, session_span."""
    n_rows = len(seq_series)
    out_seq = np.zeros((n_rows, max_seq_len), dtype=np.int32)
    use_time = ts_series is not None and target_ts is not None
    out_tb = np.zeros((n_rows, max_seq_len), dtype=np.uint8) if use_time else None
    out_ig = np.zeros((n_rows, max_seq_len), dtype=np.uint8) if use_time else None
    out_span = np.zeros((n_rows,), dtype=np.float32) if use_time else None

    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        raw_seq = _extract_left_padded_chunk(seq_series.slice(start, end - start), max_seq_len)
        mapped = emb_store.map_ids(raw_seq)
        out_seq[start:end, :] = mapped

        if use_time and out_tb is not None and out_ig is not None and out_span is not None:
            raw_ts = _extract_left_padded_chunk(ts_series.slice(start, end - start), max_seq_len)
            t_cur = target_ts[start:end, None]
            delta = np.maximum(t_cur - raw_ts, 0).astype(np.float64)
            buckets = np.floor(np.log2(delta + 1.0)).astype(np.int32) + 1
            buckets = np.clip(buckets, 1, 32).astype(np.uint8)
            valid_mask = (mapped > 0) & (raw_ts > 0)
            out_tb[start:end, :] = np.where(valid_mask, buckets, 0)

            # Inter-event gap: hist_seq_ts[i] - hist_seq_ts[i - 1] (detects session boundaries!)
            prev_ts = np.zeros_like(raw_ts)
            prev_ts[:, 1:] = raw_ts[:, :-1]
            prev_valid = np.zeros_like(valid_mask)
            prev_valid[:, 1:] = valid_mask[:, :-1]
            inter_delta = np.maximum(raw_ts - prev_ts, 0).astype(np.float64)
            ig_buckets = np.floor(np.log2(inter_delta + 1.0)).astype(np.int32) + 1
            ig_buckets = np.clip(ig_buckets, 1, 32).astype(np.uint8)
            out_ig[start:end, :] = np.where(valid_mask & prev_valid, ig_buckets, 0)

            # Session span: log1p(max_delta across valid history) / 20.0
            valid_delta = np.where(valid_mask, delta, 0.0)
            max_delta = valid_delta.max(axis=1)
            out_span[start:end] = (np.log1p(max_delta) / 20.0).astype(np.float32)

    return out_seq, out_tb, out_ig, out_span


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

    item_seq, time_buckets, inter_gap_buckets, session_span = _extract_and_map_sequences(
        df[seq_col],
        emb_store=emb_store,
        max_seq_len=max_seq_len,
        ts_series=ts_series,
        target_ts=target_ts,
    )

    hour_of_day = None
    day_of_week = None
    week_bucket = None
    ts_norm = None
    if has_time and target_ts is not None:
        # Handle both seconds and milliseconds timestamps gracefully
        ts_sec = np.where(target_ts > 10_000_000_000, target_ts // 1000, target_ts)
        hour_of_day = ((ts_sec // 3600) % 24).astype(np.uint8)
        day_of_week = ((ts_sec // 86400) % 7).astype(np.uint8)
        # MicroLens_1M_x2 global calendar span (verified via EDA: 1635975994 .. 1662984165 sec)
        t_min = 1635975994.0
        t_span = 27008171.0
        ts_norm = np.clip((ts_sec.astype(np.float64) - t_min) / t_span, 0.0, 1.0).astype(np.float32)
        week_bucket = np.clip(((ts_sec - int(t_min)) // 604800), 0, 47).astype(np.uint8)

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
        inter_gap_buckets=inter_gap_buckets,
        hour_of_day=hour_of_day,
        day_of_week=day_of_week,
        week_bucket=week_bucket,
        ts_norm=ts_norm,
        session_span=session_span,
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
        "num_time_buckets": 33,
        "has_temporal_context": train_split.hour_of_day is not None,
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
