import math
from typing import Dict, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.loader import SplitArrays


class MMCTRDataset(Dataset):
    """Lightweight Dataset kept for compatibility; use FastBatchDataLoader for training."""

    def __init__(self, split: SplitArrays) -> None:
        self.split = split
        self.length = int(split.target_item.shape[0])

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        seq = torch.from_numpy(self.split.item_seq[idx]).long()
        sample: Dict[str, torch.Tensor] = {
            "target_item": torch.tensor(self.split.target_item[idx], dtype=torch.long),
            "item_seq": seq,
            "seq_mask": seq > 0,
        }
        if self.split.time_buckets is not None:
            sample["time_buckets"] = torch.from_numpy(self.split.time_buckets[idx]).long()
        if self.split.hour_of_day is not None:
            sample["hour_of_day"] = torch.tensor(self.split.hour_of_day[idx], dtype=torch.long)
        if self.split.day_of_week is not None:
            sample["day_of_week"] = torch.tensor(self.split.day_of_week[idx], dtype=torch.long)
        if self.split.session_span is not None:
            sample["session_span"] = torch.tensor(self.split.session_span[idx], dtype=torch.float32)
        if self.split.likes_level is not None:
            sample["likes_level"] = torch.tensor(self.split.likes_level[idx], dtype=torch.long)
        if self.split.views_level is not None:
            sample["views_level"] = torch.tensor(self.split.views_level[idx], dtype=torch.long)
        if self.split.labels is not None:
            sample["label"] = torch.tensor(self.split.labels[idx], dtype=torch.float32)
        return sample


class FastBatchDataLoader:
    """Vectorized numpy batch slicer (3-5x faster than per-row DataLoader on 6M+ rows)."""

    def __init__(
        self,
        split: SplitArrays,
        batch_size: int,
        shuffle: bool = False,
        pin_memory: bool = True,
    ) -> None:
        self.split = split
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.pin_memory = bool(pin_memory and torch.cuda.is_available())
        self.n_samples = int(split.target_item.shape[0])
        self.n_batches = math.ceil(self.n_samples / self.batch_size)

    def __len__(self) -> int:
        return self.n_batches

    def _to_tensor(self, arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        t = torch.as_tensor(arr, dtype=dtype)
        return t.pin_memory() if self.pin_memory else t

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        indices = np.random.permutation(self.n_samples).astype(np.int32) if self.shuffle else None
        s = self.split

        for start in range(0, self.n_samples, self.batch_size):
            end = min(start + self.batch_size, self.n_samples)
            sl = indices[start:end] if indices is not None else slice(start, end)

            seq_t = self._to_tensor(s.item_seq[sl], torch.long)
            batch: Dict[str, torch.Tensor] = {
                "target_item": self._to_tensor(s.target_item[sl], torch.long),
                "item_seq": seq_t,
                "seq_mask": seq_t > 0,
            }
            if s.time_buckets is not None:
                batch["time_buckets"] = self._to_tensor(s.time_buckets[sl], torch.long)
            if s.inter_gap_buckets is not None:
                batch["inter_gap_buckets"] = self._to_tensor(s.inter_gap_buckets[sl], torch.long)
            if s.hour_of_day is not None:
                batch["hour_of_day"] = self._to_tensor(s.hour_of_day[sl], torch.long)
            if s.day_of_week is not None:
                batch["day_of_week"] = self._to_tensor(s.day_of_week[sl], torch.long)
            if s.week_bucket is not None:
                batch["week_bucket"] = self._to_tensor(s.week_bucket[sl], torch.long)
            if s.ts_norm is not None:
                batch["ts_norm"] = self._to_tensor(s.ts_norm[sl], torch.float32)
            if s.session_span is not None:
                batch["session_span"] = self._to_tensor(s.session_span[sl], torch.float32)
            if s.target_loo_ctr is not None:
                batch["target_loo_ctr"] = self._to_tensor(s.target_loo_ctr[sl], torch.float32)
            if s.likes_level is not None:
                batch["likes_level"] = self._to_tensor(s.likes_level[sl], torch.long)
            if s.views_level is not None:
                batch["views_level"] = self._to_tensor(s.views_level[sl], torch.long)
            if s.labels is not None:
                batch["label"] = self._to_tensor(s.labels[sl], torch.float32)
            yield batch


def build_dataloader(
    split: SplitArrays,
    batch_size: int,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> FastBatchDataLoader:
    """Create a vectorized FastBatchDataLoader (no multi-worker RAM duplication in Colab)."""
    del num_workers
    return FastBatchDataLoader(
        split=split,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=pin_memory,
    )
