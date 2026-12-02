from typing import Dict

import torch
from torch.utils.data import DataLoader, Dataset

from src.data.loader import SplitArrays


class MMCTRDataset(Dataset):
    """Lightweight tensor-backed Dataset optimized for fast Colab DataLoader throughput."""

    def __init__(self, split: SplitArrays) -> None:
        self.target_item = split.target_item
        self.item_seq = split.item_seq
        self.seq_mask = split.seq_mask
        self.likes_level = split.likes_level
        self.views_level = split.views_level
        self.labels = split.labels
        self.length = int(self.target_item.shape[0])

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample: Dict[str, torch.Tensor] = {
            "target_item": torch.tensor(self.target_item[idx], dtype=torch.long),
            "item_seq": torch.from_numpy(self.item_seq[idx]).long(),
            "seq_mask": torch.from_numpy(self.seq_mask[idx]).bool(),
        }
        if self.likes_level is not None:
            sample["likes_level"] = torch.tensor(self.likes_level[idx], dtype=torch.long)
        if self.views_level is not None:
            sample["views_level"] = torch.tensor(self.views_level[idx], dtype=torch.long)
        if self.labels is not None:
            sample["label"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return sample


def build_dataloader(
    split: SplitArrays,
    batch_size: int,
    shuffle: bool = False,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> DataLoader:
    """Create a DataLoader with Colab-friendly defaults."""
    dataset = MMCTRDataset(split)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        drop_last=False,
    )
