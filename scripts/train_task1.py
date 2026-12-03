#!/usr/bin/env python3
"""Train disjoint Task 1 Multimodal Embedding Alignment model and export 128-d Parquet."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import polars as pl
import torch
import yaml
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.task1_loader import (
    Task1MultimodalStore,
    Task1SequenceLoader,
    load_task1_multimodal_features,
    load_unique_user_sequences,
)
from src.models.task1_encoder import Task1AlignmentModel
from src.utils import save_checkpoint, seed_everything


def train_one_epoch(
    model: Task1AlignmentModel,
    loader: Task1SequenceLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_clip_norm: float,
) -> Dict[str, float]:
    model.train()
    tot_loss = 0.0
    tot_seq = 0.0
    tot_cm = 0.0
    n_steps = 0

    for batch in tqdm(loader, desc="Task1 Train", leave=False):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            if "input_seq" in batch:
                out = model.forward_causal(
                    batch["input_seq"].to(device, non_blocking=True),
                    batch["target_seq"].to(device, non_blocking=True),
                    batch["valid_mask"].to(device, non_blocking=True),
                )
            else:
                out = model(
                    batch["ctx_seq"].to(device, non_blocking=True),
                    batch["ctx_mask"].to(device, non_blocking=True),
                    batch["target_item"].to(device, non_blocking=True),
                )
            loss = out["loss"]

        scaler.scale(loss).backward()
        if grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        tot_loss += float(loss.item())
        tot_seq += float(out["seq_loss"].item())
        tot_cm += float(out["cm_loss"].item())
        n_steps += 1

    denom = max(n_steps, 1)
    return {
        "loss": tot_loss / denom,
        "seq_loss": tot_seq / denom,
        "cm_loss": tot_cm / denom,
    }


@torch.no_grad()
def evaluate_retrieval(
    model: Task1AlignmentModel,
    loader: Task1SequenceLoader,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    """Evaluate in-batch Recall@10 and MRR on held-out train user sequences."""
    model.eval()
    tot_loss = 0.0
    tot_r10 = 0.0
    tot_mrr = 0.0
    tot_samples = 0

    for batch in tqdm(loader, desc="Task1 Valid", leave=False):
        ctx_seq = batch["ctx_seq"].to(device, non_blocking=True)
        ctx_mask = batch["ctx_mask"].to(device, non_blocking=True)
        target_item = batch["target_item"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            out = model(ctx_seq, ctx_mask, target_item)

        logits = out["logits"]  # (B, B)
        bsz = logits.size(0)
        targets = torch.arange(bsz, device=device)

        # Rank of true positive in each row (1-based)
        pos_scores = logits.diag().unsqueeze(1)
        ranks = (logits > pos_scores).sum(dim=1) + 1  # (B,)
        r10 = (ranks <= 10).float().sum().item()
        mrr = (1.0 / ranks.float()).sum().item()

        tot_loss += float(out["seq_loss"].item()) * bsz
        tot_r10 += r10
        tot_mrr += mrr
        tot_samples += bsz

    denom = max(tot_samples, 1)
    return {
        "val_seq_loss": tot_loss / denom,
        "recall_at_10": tot_r10 / denom,
        "mrr": tot_mrr / denom,
    }


@torch.no_grad()
def export_item_embeddings(
    model: Task1AlignmentModel,
    store: Task1MultimodalStore,
    output_path: Path,
    device: torch.device,
    batch_size: int = 4096,
) -> Path:
    """Export aligned 128-d embeddings for all items to Parquet (drop-in for Task 2)."""
    model.eval()
    n_items = store.num_items
    emb_dim = model.item_encoder.output_dim
    all_embs = np.zeros((n_items, emb_dim), dtype=np.float32)

    for start in range(0, n_items, batch_size):
        end = min(start + batch_size, n_items)
        # Contiguous indices are 1..n_items (0 is PAD)
        idx = torch.arange(start + 1, end + 1, dtype=torch.long, device=device)
        fused, _, _ = model.item_encoder.encode_unique(idx)
        all_embs[start:end] = fused.float().cpu().numpy()

    if np.isnan(all_embs).any() or np.isinf(all_embs).any():
        raise ValueError("Exported Task 1 embeddings contain NaN or Inf values.")

    df = pl.DataFrame(
        {
            "item_id": pl.Series(store.sorted_item_ids, dtype=pl.Int64),
            "item_emb_d128": pl.Series(all_embs, dtype=pl.Array(pl.Float32, emb_dim)),
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output_path)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train disjoint Task 1 128-d embedding alignment")
    parser.add_argument("--config", type=str, required=True, help="Path to task1 YAML config")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory with Parquet files")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for Task 1 outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"].get("use_amp", True) and device.type == "cuda")

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = cfg["data"]
    print(f"Device: {device} | AMP: {use_amp}")
    print("Loading Task 1 multimodal item features (BERT + CLIPRN50 + tags + engagement)...")
    store = load_task1_multimodal_features(
        data_dir=data_dir,
        raw_feature_file=data_cfg.get("item_raw_feature_file", "item_raw_feature.parquet"),
        item_info_file=data_cfg.get("item_info_file", "item_info.parquet"),
    )
    print(
        f"Loaded {store.num_items:,} items | txt_dim={store.txt_dim}, img_dim={store.img_dim}, "
        f"tags={store.num_tags:,}"
    )

    max_ctx_len = int(data_cfg.get("max_ctx_len", 32))
    print("Extracting unique unlabeled user sequences from train.parquet...")
    tr_seqs, tr_lens, va_seqs, va_lens = load_unique_user_sequences(
        train_path=data_dir / data_cfg.get("train_file", "train.parquet"),
        store=store,
        max_seq_len=max_ctx_len + 1,
        min_seq_len=int(data_cfg.get("min_seq_len", 3)),
        val_ratio=float(data_cfg.get("val_ratio", 0.05)),
        seed=seed,
    )
    print(f"Unique train users: {len(tr_seqs):,} | Task 1 val users: {len(va_seqs):,}")

    train_cfg = cfg["training"]
    m_cfg = cfg["model"]
    causal_multi = bool(m_cfg.get("causal_multi", False))

    train_loader = Task1SequenceLoader(
        tr_seqs,
        tr_lens,
        batch_size=int(train_cfg["batch_size"]),
        max_ctx_len=max_ctx_len,
        shuffle=True,
        random_crop=not causal_multi,
        causal_multi=causal_multi,
    )
    val_loader = Task1SequenceLoader(
        va_seqs,
        va_lens,
        batch_size=int(train_cfg.get("eval_batch_size", 1024)),
        max_ctx_len=max_ctx_len,
        shuffle=False,
        random_crop=False,
        causal_multi=False,
    )

    model = Task1AlignmentModel(
        store=store,
        output_dim=int(m_cfg.get("output_emb_dim", 128)),
        hidden_dim=int(m_cfg.get("hidden_dim", 256)),
        max_ctx_len=max_ctx_len,
        n_layers=int(m_cfg.get("n_layers", 2)),
        n_heads=int(m_cfg.get("n_heads", 4)),
        temperature=float(m_cfg.get("temperature", 0.07)),
        cross_modal_weight=float(m_cfg.get("cross_modal_weight", 0.1)),
        max_causal_positions=int(m_cfg.get("max_causal_positions", 2048)),
        dropout=float(m_cfg.get("dropout", 0.15)),
        use_collab_residual=bool(m_cfg.get("use_collab_residual", False)),
        collab_dropout=float(m_cfg.get("collab_dropout", 0.35)),
    ).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Task1AlignmentModel trainable params: {trainable:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    epochs = int(train_cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=float(train_cfg.get("min_lr", 1e-5)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    patience = int(train_cfg.get("early_stopping_patience", 2))
    grad_clip = float(train_cfg.get("grad_clip_norm", 5.0))

    best_r10 = 0.0
    no_improve = 0
    history = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_stats = train_one_epoch(
            model, train_loader, optimizer, scaler, device, use_amp, grad_clip
        )
        va_stats = evaluate_retrieval(model, val_loader, device, use_amp)
        scheduler.step()
        elapsed = time.time() - t0

        r10 = va_stats["recall_at_10"]
        mrr = va_stats["mrr"]
        record = {
            "epoch": epoch,
            "train_loss": round(tr_stats["loss"], 5),
            "train_seq_loss": round(tr_stats["seq_loss"], 5),
            "train_cm_loss": round(tr_stats["cm_loss"], 5),
            "val_seq_loss": round(va_stats["val_seq_loss"], 5),
            "val_recall_at_10": round(r10, 5),
            "val_mrr": round(mrr, 5),
            "seconds": round(elapsed, 1),
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"tr_loss={tr_stats['loss']:.4f} (seq={tr_stats['seq_loss']:.4f}, cm={tr_stats['cm_loss']:.4f}) | "
            f"val_seq={va_stats['val_seq_loss']:.4f} | val_R@10={r10:.5f} | val_MRR={mrr:.5f} | {elapsed:.1f}s"
        )

        if r10 > best_r10:
            best_r10 = r10
            no_improve = 0
            save_checkpoint(
                output_dir / "task1_best.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_auc=best_r10,
                config=cfg,
            )
            print(f"  -> New best Task 1 Recall@10 ({best_r10:.5f}) saved.")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered after {patience} epochs without R@10 improvement.")
                break

    # Load best checkpoint and export 128-d Parquet for Task 2
    ckpt = torch.load(output_dir / "task1_best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    emb_out = export_item_embeddings(
        model=model,
        store=store,
        output_path=output_dir / "item_emb_task1.parquet",
        device=device,
    )
    print(f"Exported aligned 128-d embeddings ({store.num_items:,} items) to: {emb_out}")

    with open(output_dir / "task1_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"best_val_recall_at_10": best_r10, "history": history}, f, indent=2)


if __name__ == "__main__":
    main()
