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
        if self.shuffle:
            indices = np.random.permutation(self.n_samples).astype(np.int32)
        else:
            indices = None

        s = self.split
        for start in range(0, self.n_samples, self.batch_size):
            end = min(start + self.batch_size, self.n_samples)
            if indices is not None:
                idx = indices[start:end]
                target = s.target_item[idx]
                seq = s.item_seq[idx]
                tb = s.time_buckets[idx] if s.time_buckets is not None else None
                likes = s.likes_level[idx] if s.likes_level is not None else None
                views = s.views_level[idx] if s.views_level is not None else None
                labels = s.labels[idx] if s.labels is not None else None
            else:
                target = s.target_item[start:end]
                seq = s.item_seq[start:end]
                tb = s.time_buckets[start:end] if s.time_buckets is not None else None
                likes = s.likes_level[start:end] if s.likes_level is not None else None
                views = s.views_level[start:end] if s.views_level is not None else None
                labels = s.labels[start:end] if s.labels is not None else None

            seq_t = self._to_tensor(seq, torch.long)
            batch: Dict[str, torch.Tensor] = {
                "target_item": self._to_tensor(target, torch.long),
                "item_seq": seq_t,
                "seq_mask": seq_t > 0,
            }
            if tb is not None:
                batch["time_buckets"] = self._to_tensor(tb, torch.long)
            if likes is not None:
                batch["likes_level"] = self._to_tensor(likes, torch.long)
            if views is not None:
                batch["views_level"] = self._to_tensor(views, torch.long)
            if labels is not None:
                batch["label"] = self._to_tensor(labels, torch.float32)
            yield batch


def build_dataloader(
    split: SplitArrays,
    batch_size: int,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> FastBatchDataLoader:
    """Create a vectorized FastBatchDataLoader (no multi-worker RAM duplication in Colab)."""
    del num_workers  # unused: vectorized batch slicing runs in-process without Python row loops
    return FastBatchDataLoader(
        split=split,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=pin_memory,
    )
