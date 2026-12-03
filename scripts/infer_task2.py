#!/usr/bin/env python3
"""Run Task 2 inference on test_unlabeled.parquet and generate Codabench submission CSV."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data import build_dataloader, load_item_embeddings, load_split_arrays
from src.models import build_model
from src.utils import generate_submission, load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer Task 2 CTR model and write submission CSV")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory with Parquet files")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to write submission")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    parser.add_argument(
        "--emb_path",
        type=str,
        default=None,
        help="Optional override path to 128-d item embeddings Parquet",
    )
    parser.add_argument(
        "--submission_name",
        type=str,
        default="prediction.csv",
        help="Output CSV filename (columns: ID,Task1&2)",
    )
    return parser.parse_args()


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool,
) -> np.ndarray:
    model.eval()
    preds = []
    for batch in tqdm(loader, desc="Predict", leave=False):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(batch)
            probs = torch.sigmoid(logits)
        preds.append(probs.float().cpu().numpy())
    return np.concatenate(preds, axis=0)


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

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

    print(f"Loading item embeddings from: {emb_path}")
    emb_store = load_item_embeddings(
        emb_path=emb_path,
        item_id_col=cols_cfg["emb_item_id"],
        emb_col=cols_cfg["emb_vector"],
        item_info_path=item_info_path,
        item_raw_feature_path=item_raw_path,
        tags_col=cols_cfg.get("item_tags", "item_tags"),
    )

    print("Loading test_unlabeled split...")
    test_split = load_split_arrays(
        data_dir / data_cfg["test_file"],
        emb_store=emb_store,
        columns_cfg=cols_cfg,
        max_seq_len=int(data_cfg.get("max_seq_len", 64)),
        use_side_features=bool(data_cfg.get("use_side_features", True)),
        use_time_features=bool(data_cfg.get("use_time_features", True)),
        is_test=True,
    )
    print(f"Test samples: {len(test_split.target_item):,}")

    # Load metadata from checkpoint so side-feature cardinalities match training
    ckpt_peek = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    metadata = ckpt_peek.get("metadata") or {}

    model = build_model(
        cfg["model"],
        emb_store.embeddings,
        metadata,
        item_tags_table=emb_store.item_tags,
        item_likes_table=emb_store.item_likes,
        item_views_table=emb_store.item_views,
    ).to(device)
    ckpt = load_checkpoint(args.checkpoint, model=model, map_location=device)
    print(
        f"Loaded checkpoint {args.checkpoint} "
        f"(epoch={ckpt.get('epoch')}, best_auc={ckpt.get('best_auc', 0.0):.6f})"
    )

    test_loader = build_dataloader(
        test_split,
        batch_size=int(cfg["training"].get("eval_batch_size", 4096)),
        shuffle=False,
        num_workers=int(cfg["training"].get("num_workers", 2)),
    )

    preds = predict(model, test_loader, device=device, use_amp=use_amp)
    out_csv = generate_submission(
        ids=test_split.row_ids,
        preds=preds,
        output_path=output_dir / args.submission_name,
        create_zip=True,
    )
    print(
        f"Submission saved to {out_csv} (and {out_csv.with_suffix('.zip')}) | "
        f"min={preds.min():.6f}, mean={preds.mean():.6f}, max={preds.max():.6f}"
    )


if __name__ == "__main__":
    main()
