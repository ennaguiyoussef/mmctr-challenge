#!/usr/bin/env python3
"""Train a single Task 2 CTR neural network (e.g., DIN baseline) on MicroLens_1M_x2."""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data import build_dataloader, load_item_embeddings, load_split_arrays
from src.data.loader import compute_train_item_stats, infer_side_feature_cardinalities
from src.models import build_model
from src.utils import ModelEMA, evaluate_predictions, save_checkpoint, seed_everything


def pairwise_auc_loss(logits: torch.Tensor, labels: torch.Tensor, max_pos: int = 256, max_neg: int = 512) -> torch.Tensor:
    """Fast in-batch pairwise logistic ranking loss directly optimizing ROC-AUC."""
    pos = logits[labels > 0.5].float()
    neg = logits[labels < 0.5].float()
    if pos.numel() == 0 or neg.numel() == 0:
        return torch.tensor(0.0, device=logits.device)
    if pos.numel() > max_pos:
        pos = pos[torch.randperm(pos.numel(), device=logits.device)[:max_pos]]
    if neg.numel() > max_neg:
        neg = neg[torch.randperm(neg.numel(), device=logits.device)[:max_neg]]
    diff = pos.unsqueeze(1) - neg.unsqueeze(0)  # (P, N)
    return F.softplus(-diff).mean()


def move_batch_to_device(
    batch: Dict[str, torch.Tensor], device: torch.device
) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_clip_norm: float,
    pairwise_auc_weight: float = 0.0,
    step_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    ema: Optional[ModelEMA] = None,
    half_epoch_callback=None,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    mid_step = len(loader) // 2

    for step, batch in enumerate(tqdm(loader, desc="Train", leave=False), start=1):
        batch = move_batch_to_device(batch, device)
        labels = batch["label"]

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(batch)
            loss = criterion(logits, labels)
            if pairwise_auc_weight > 0.0:
                loss = loss + pairwise_auc_weight * pairwise_auc_loss(logits, labels)

        scaler.scale(loss).backward()
        if grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        if step_scheduler is not None:
            step_scheduler.step()
        if ema is not None:
            ema.update(model)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

        if half_epoch_callback is not None and step == mid_step:
            half_epoch_callback()
            model.train()

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool,
) -> Tuple[Dict[str, float], np.ndarray]:
    model.eval()
    all_preds = []
    all_labels = []

    for batch in tqdm(loader, desc="Valid", leave=False):
        labels = batch["label"].numpy()
        batch = move_batch_to_device(batch, device)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(batch)
            probs = torch.sigmoid(logits)
        all_preds.append(probs.float().cpu().numpy())
        all_labels.append(labels)

    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    metrics = evaluate_predictions(y_true, y_pred)
    return metrics, y_pred


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Task 2 CTR model")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory with Parquet files")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory for checkpoints/logs")
    parser.add_argument(
        "--emb_path",
        type=str,
        default=None,
        help="Optional override path to 128-d item embeddings Parquet (e.g., Task 1 output)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"].get("use_amp", True) and device.type == "cuda")

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = cfg["data"]
    cols_cfg = data_cfg["columns"]
    emb_path = Path(args.emb_path) if args.emb_path else data_dir / data_cfg["item_emb_file"]
    item_info_path = data_dir / data_cfg.get("item_info_file", "item_info.parquet")
    item_raw_path = data_dir / data_cfg.get("item_raw_feature_file", "item_raw_feature.parquet")

    print(f"Device: {device} | AMP: {use_amp}")
    print(f"Loading item embeddings from: {emb_path}")
    emb_store = load_item_embeddings(
        emb_path=emb_path,
        item_id_col=cols_cfg["emb_item_id"],
        emb_col=cols_cfg["emb_vector"],
        item_info_path=item_info_path,
        item_raw_feature_path=item_raw_path,
        tags_col=cols_cfg.get("item_tags", "item_tags"),
    )
    print(
        f"Loaded {emb_store.num_items:,} item embeddings (dim={emb_store.emb_dim}) | "
        f"tags vocab={emb_store.num_tags:,}"
    )

    max_seq_len = int(data_cfg.get("max_seq_len", 64))
    use_side = bool(data_cfg.get("use_side_features", True))
    use_time = bool(data_cfg.get("use_time_features", True))

    print("Loading train and valid splits...")
    train_split = load_split_arrays(
        data_dir / data_cfg["train_file"],
        emb_store=emb_store,
        columns_cfg=cols_cfg,
        max_seq_len=max_seq_len,
        use_side_features=use_side,
        use_time_features=use_time,
        is_test=False,
    )
    valid_split = load_split_arrays(
        data_dir / data_cfg["valid_file"],
        emb_store=emb_store,
        columns_cfg=cols_cfg,
        max_seq_len=max_seq_len,
        use_side_features=use_side,
        use_time_features=use_time,
        is_test=False,
    )
    print(f"Train samples: {len(train_split.target_item):,} | Valid samples: {len(valid_split.target_item):,}")

    item_stats = compute_train_item_stats(train_split, emb_store.num_items)
    train_split.target_loo_ctr = item_stats["train_loo_ctr"]

    metadata = infer_side_feature_cardinalities(train_split, valid_split)
    metadata["emb_dim"] = emb_store.emb_dim
    metadata["num_items"] = emb_store.num_items
    metadata["num_tags"] = emb_store.num_tags
    metadata["item_likes_cardinality"] = emb_store.item_likes_cardinality
    metadata["item_views_cardinality"] = emb_store.item_views_cardinality
    metadata["max_seq_len"] = max_seq_len

    train_cfg = cfg["training"]
    train_loader = build_dataloader(
        train_split,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 0)),
    )
    valid_loader = build_dataloader(
        valid_split,
        batch_size=int(train_cfg.get("eval_batch_size", 8192)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
    )

    model = build_model(
        cfg["model"],
        emb_store.embeddings,
        metadata,
        item_tags_table=emb_store.item_tags,
        item_likes_table=emb_store.item_likes,
        item_views_table=emb_store.item_views,
        item_freq_table=item_stats["item_freq"],
        item_ctr_table=item_stats["item_ctr"],
        item_first_ts_table=item_stats["item_first_ts"],
        item_mean_ts_table=item_stats["item_mean_ts"],
    ).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {cfg['model']['name']} | Trainable params: {trainable_params:,}")

    # Differential weight decay: optional higher WD on sparse id_embedding, 0 on norms/biases
    base_wd = float(train_cfg.get("weight_decay", 1e-4))
    id_wd = float(train_cfg.get("id_weight_decay", base_wd))
    id_decay_params = []
    dense_decay_params = []
    no_decay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name.lower() or "bias" in name.lower():
            no_decay_params.append(p)
        elif "id_embedding" in name:
            id_decay_params.append(p)
        else:
            dense_decay_params.append(p)

    param_groups = [
        {"params": dense_decay_params, "weight_decay": base_wd},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    if id_decay_params:
        param_groups.append({"params": id_decay_params, "weight_decay": id_wd})

    base_lr = float(train_cfg["lr"])
    min_lr = float(train_cfg.get("min_lr", 1e-5))
    optimizer = torch.optim.AdamW(param_groups, lr=base_lr)

    epochs = int(train_cfg["epochs"])
    use_step_sched = bool(train_cfg.get("step_scheduler", False))
    if use_step_sched:
        total_steps = epochs * len(train_loader)
        warmup_steps = max(1, int(total_steps * float(train_cfg.get("warmup_ratio", 0.08))))
        min_ratio = min_lr / max(base_lr, 1e-12)

        def _lr_lambda(cur_step: int) -> float:
            if cur_step < warmup_steps:
                return float(cur_step + 1) / float(warmup_steps)
            progress = float(cur_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
            return min_ratio + (1.0 - min_ratio) * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=min_lr,
        )

    use_ema = bool(train_cfg.get("use_ema", False))
    ema = ModelEMA(model, decay=float(train_cfg.get("ema_decay", 0.9985))) if use_ema else None
    if use_ema:
        print(f"EMA enabled (decay={ema.decay}) | Step-wise warmup+cosine={use_step_sched}")

    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    patience = int(train_cfg.get("early_stopping_patience", 3))
    grad_clip = float(train_cfg.get("grad_clip_norm", 5.0))
    eval_half = bool(train_cfg.get("eval_half_epoch", False))
    pairwise_auc_weight = float(train_cfg.get("pairwise_auc_weight", 0.0))

    best_auc = 0.0
    no_improve = 0
    history = []

    def _eval_and_maybe_save(epoch_tag: float) -> Tuple[Dict[str, float], bool]:
        nonlocal best_auc
        if ema is not None:
            with ema.apply_to(model):
                metrics, _ = evaluate(model, valid_loader, device, use_amp)
                val_auc = metrics["auc"]
                saved = False
                if val_auc > best_auc:
                    best_auc = val_auc
                    ckpt_path = save_checkpoint(
                        output_dir / "best_model.pt",
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=epoch_tag,
                        best_auc=best_auc,
                        config=cfg,
                        metadata=metadata,
                    )
                    print(f"  -> New best EMA AUC ({best_auc:.6f}) saved to {ckpt_path}")
                    saved = True
                return metrics, saved

        metrics, _ = evaluate(model, valid_loader, device, use_amp)
        val_auc = metrics["auc"]
        saved = False
        if val_auc > best_auc:
            best_auc = val_auc
            ckpt_path = save_checkpoint(
                output_dir / "best_model.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch_tag,
                best_auc=best_auc,
                config=cfg,
                metadata=metadata,
            )
            print(f"  -> New best AUC ({best_auc:.6f}) saved to {ckpt_path}")
            saved = True
        return metrics, saved

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        improved_this_epoch = False

        def _half_cb() -> None:
            nonlocal improved_this_epoch
            mid_metrics, saved = _eval_and_maybe_save(epoch - 0.5)
            print(
                f"  [Mid-Epoch {epoch - 0.5:.1f}/{epochs:02d}] "
                f"valid_auc={mid_metrics['auc']:.6f} | valid_logloss={mid_metrics['logloss']:.5f}"
            )
            if saved:
                improved_this_epoch = True

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler,
            device,
            use_amp,
            grad_clip,
            pairwise_auc_weight=pairwise_auc_weight,
            step_scheduler=scheduler if use_step_sched else None,
            ema=ema,
            half_epoch_callback=_half_cb if eval_half else None,
        )
        valid_metrics, saved_end = _eval_and_maybe_save(float(epoch))
        if not use_step_sched:
            scheduler.step()
        elapsed = time.time() - t0

        lr_now = optimizer.param_groups[0]["lr"]
        val_auc = valid_metrics["auc"]
        val_ll = valid_metrics["logloss"]

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "valid_auc": round(val_auc, 6),
            "valid_logloss": round(val_ll, 6),
            "lr": lr_now,
            "seconds": round(elapsed, 1),
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.5f} | valid_auc={val_auc:.6f} | "
            f"valid_logloss={val_ll:.5f} | lr={lr_now:.2e} | {elapsed:.1f}s"
        )

        if saved_end or improved_this_epoch:
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping triggered after {patience} epochs without AUC improvement.")
                break

    metrics_path = output_dir / "train_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({"best_valid_auc": best_auc, "history": history}, f, indent=2)
    print(f"Training complete. Best Valid AUC: {best_auc:.6f}. Metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
