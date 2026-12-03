from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple

import numpy as np
import polars as pl
import torch


@dataclass
class Task1MultimodalStore:
    """Contiguous multimodal feature store for all items (row 0 reserved for PAD)."""

    sorted_item_ids: np.ndarray  # (N,), int64
    txt_emb: np.ndarray  # (N + 1, 768), float32
    img_emb: np.ndarray  # (N + 1, 1024), float32
    base_emb: np.ndarray  # (N + 1, 128), float32 (provided item_emb_d128)
    item_tags: np.ndarray  # (N + 1, T), int32
    likes_level: np.ndarray  # (N + 1,), int32
    views_level: np.ndarray  # (N + 1,), int32
    num_tags: int
    likes_cardinality: int
    views_cardinality: int

    @property
    def num_items(self) -> int:
        return int(self.sorted_item_ids.shape[0])

    @property
    def txt_dim(self) -> int:
        return int(self.txt_emb.shape[1])

    @property
    def img_dim(self) -> int:
        return int(self.img_emb.shape[1])

    @property
    def base_dim(self) -> int:
        return int(self.base_emb.shape[1])

    def map_ids(self, raw_ids: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw_ids, dtype=np.int64)
        orig_shape = raw.shape
        flat = raw.ravel()
        pos = np.searchsorted(self.sorted_item_ids, flat)
        in_bounds = pos < len(self.sorted_item_ids)
        safe_pos = np.where(in_bounds, pos, 0)
        matched = in_bounds & (self.sorted_item_ids[safe_pos] == flat)
        mapped = np.where(matched, safe_pos + 1, 0).astype(np.int32)
        return mapped.reshape(orig_shape)


def load_task1_multimodal_features(
    data_dir: str | Path,
    raw_feature_file: str = "item_raw_feature.parquet",
    item_info_file: str = "item_info.parquet",
) -> Task1MultimodalStore:
    """Load BERT text, CLIP image, base 128-d emb, tags, likes_level, views_level for all items."""
    data_dir = Path(data_dir)
    raw_df = (
        pl.read_parquet(
            data_dir / raw_feature_file,
            columns=["item_id", "txt_emb_BERT", "img_emb_CLIPRN50", "likes_level", "views_level"],
        )
        .filter(pl.col("item_id") != 0)
        .sort("item_id")
    )
    info_df = (
        pl.read_parquet(
            data_dir / item_info_file,
            columns=["item_id", "item_tags", "item_emb_d128"],
        )
        .filter(pl.col("item_id") != 0)
        .sort("item_id")
    )

    sorted_ids = info_df["item_id"].to_numpy().astype(np.int64, copy=False)
    n_items = len(sorted_ids)
    joined = info_df.join(raw_df, on="item_id", how="left")

    tag_series = joined["item_tags"]
    if isinstance(tag_series.dtype, pl.Array):
        raw_tags = np.nan_to_num(tag_series.to_numpy(), nan=0).astype(np.int32, copy=False)
    else:
        raw_tags = np.stack([t if t is not None else [0] * 5 for t in tag_series.to_list()]).astype(np.int32)
    raw_tags = np.clip(raw_tags, 0, None)
    item_tags = np.vstack([np.zeros((1, raw_tags.shape[1]), dtype=np.int32), raw_tags])

    def _extract_vec(col_name: str, expected_dim: int) -> np.ndarray:
        s = joined[col_name]
        if isinstance(s.dtype, pl.Array) and s.null_count() == 0:
            mat = s.to_numpy().astype(np.float32, copy=False)
        else:
            mat = np.zeros((n_items, expected_dim), dtype=np.float32)
            for i, val in enumerate(s.to_list()):
                if val is not None:
                    mat[i] = val
        mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
        return np.vstack([np.zeros((1, mat.shape[1]), dtype=np.float32), mat])

    txt_emb = _extract_vec("txt_emb_BERT", 768)
    img_emb = _extract_vec("img_emb_CLIPRN50", 1024)
    base_emb = _extract_vec("item_emb_d128", 128)

    likes = np.clip(joined["likes_level"].fill_null(0).to_numpy(), 0, None).astype(np.int32)
    views = np.clip(joined["views_level"].fill_null(0).to_numpy(), 0, None).astype(np.int32)
    likes_level = np.concatenate([[0], likes])
    views_level = np.concatenate([[0], views])

    return Task1MultimodalStore(
        sorted_item_ids=sorted_ids,
        txt_emb=txt_emb,
        img_emb=img_emb,
        base_emb=base_emb,
        item_tags=item_tags,
        likes_level=likes_level,
        views_level=views_level,
        num_tags=int(item_tags.max()) + 1,
        likes_cardinality=int(likes_level.max()) + 2,
        views_cardinality=int(views_level.max()) + 2,
    )


def load_unique_user_sequences(
    train_path: str | Path,
    store: Task1MultimodalStore,
    max_seq_len: int = 33,
    min_seq_len: int = 3,
    val_ratio: float = 0.05,
    seed: int = 42,
    chunk_size: int = 500_000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract one longest unlabeled hist_seq per unique train user (strictly no CTR labels)."""
    df = (
        pl.scan_parquet(train_path)
        .select(["user_id", "hist_seq"])
        .with_columns(
            pl.col("hist_seq")
            .cast(pl.List(pl.Int64))
            .fill_null([])
            .list.eval(pl.element().filter(pl.element() > 0))
            .alias("hist_seq")
        )
        .with_columns(pl.col("hist_seq").list.len().alias("_len"))
        .filter(pl.col("_len") >= min_seq_len)
        .sort("_len", descending=True)
        .unique(subset=["user_id"], keep="first")
        .select(["hist_seq"])
        .collect()
    )

    n_users = len(df)
    seqs = np.zeros((n_users, max_seq_len), dtype=np.int32)
    pad_lit = pl.lit([0] * max_seq_len, dtype=pl.List(pl.Int64))

    series = df["hist_seq"]
    for start in range(0, n_users, chunk_size):
        end = min(start + chunk_size, n_users)
        chunk = series.slice(start, end - start)
        arr = (
            pl.DataFrame({"s": chunk})
            .select(
                pl.concat_list(
                    [
                        pl.col("s").list.tail(max_seq_len),
                        pad_lit,
                    ]
                )
                .list.head(max_seq_len)
                .list.to_array(max_seq_len)
            )
            .to_series()
            .to_numpy()
        )
        mapped = store.map_ids(arr)
        for i in range(end - start):
            row = mapped[i]
            nz = row[row > 0]
            if len(nz) > 0:
                seqs[start + i, : len(nz)] = nz

    lens = (seqs > 0).sum(axis=1).astype(np.int32)
    keep = lens >= min_seq_len
    seqs = seqs[keep]
    lens = lens[keep]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(seqs))
    n_val = max(1, int(len(seqs) * val_ratio))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    return seqs[tr_idx], lens[tr_idx], seqs[val_idx], lens[val_idx]


class Task1SequenceLoader:
    """Fast vectorized sequence batcher supporting single-target and causal multi-position modes."""

    def __init__(
        self,
        seqs: np.ndarray,
        lens: np.ndarray,
        batch_size: int,
        max_ctx_len: int = 32,
        shuffle: bool = True,
        random_crop: bool = True,
        causal_multi: bool = False,
    ) -> None:
        self.seqs = seqs
        self.lens = lens
        self.batch_size = int(batch_size)
        self.max_ctx_len = int(max_ctx_len)
        self.shuffle = bool(shuffle)
        self.random_crop = bool(random_crop)
        self.causal_multi = bool(causal_multi)
        self.n_samples = len(seqs)
        self.n_batches = math.ceil(self.n_samples / self.batch_size)

    def __len__(self) -> int:
        return self.n_batches

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        if self.shuffle:
            indices = np.random.permutation(self.n_samples).astype(np.int32)
        else:
            indices = np.arange(self.n_samples, dtype=np.int32)

        for start in range(0, self.n_samples, self.batch_size):
            end = min(start + self.batch_size, self.n_samples)
            idx = indices[start:end]
            batch_seqs = self.seqs[idx]  # (B, L_raw) right-padded
            batch_lens = self.lens[idx]  # (B,) >= 3
            bsz = len(idx)

            if self.causal_multi:
                # Right-padded input_seq = seq[:, :-1], target_seq = seq[:, 1:]
                inp = batch_seqs[:, : self.max_ctx_len]
                tgt = batch_seqs[:, 1 : self.max_ctx_len + 1]
                inp_t = torch.from_numpy(inp).long()
                tgt_t = torch.from_numpy(tgt).long()
                yield {
                    "input_seq": inp_t,
                    "target_seq": tgt_t,
                    "valid_mask": (inp_t > 0) & (tgt_t > 0),
                }
                continue

            if self.random_crop:
                t_pos = (np.random.rand(bsz) * (batch_lens - 2)).astype(np.int32) + 2
            else:
                t_pos = batch_lens - 1

            targets = batch_seqs[np.arange(bsz), t_pos]
            if (targets == 0).any():
                raise RuntimeError("Found PAD target_item=0 in Task 1 batch.")

            ctx = np.zeros((bsz, self.max_ctx_len), dtype=np.int32)
            for i in range(bsz):
                t = int(t_pos[i])
                s0 = max(0, t - self.max_ctx_len)
                seg = batch_seqs[i, s0:t]
                ctx[i, self.max_ctx_len - len(seg) :] = seg

            ctx_t = torch.from_numpy(ctx).long()
            yield {
                "ctx_seq": ctx_t,
                "ctx_mask": ctx_t > 0,
                "target_item": torch.from_numpy(targets).long(),
            }
