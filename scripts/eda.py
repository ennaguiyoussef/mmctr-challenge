#!/usr/bin/env python3
"""Polars EDA script for the WWW 2025 MM-CTR Challenge (MicroLens_1M_x2)."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import polars as pl

EXPECTED_FILES = [
    "train.parquet",
    "valid.parquet",
    "test_unlabeled.parquet",
    "item_info.parquet",
    "item_emb.parquet",
    "item_seq.parquet",
]


def _find_col(columns: List[str], candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in columns:
            return c
    return None


def _sequence_stats(series: pl.Series) -> Dict[str, Any]:
    """Compute sequence length stats (counts non-zero items for padded arrays/lists)."""
    dtype = series.dtype
    if isinstance(dtype, pl.Array):
        arr = series.to_numpy()
        lengths = (arr != 0).sum(axis=1)
        raw_width = int(arr.shape[1]) if arr.ndim == 2 else None
    elif isinstance(dtype, pl.List):
        # Count non-zero entries in each list via Polars expression
        lengths = (
            pl.DataFrame({"s": series})
            .select(pl.col("s").list.eval(pl.element() != 0).list.sum().fill_null(0))
            .to_series()
            .to_numpy()
        )
        raw_width = None
    else:
        return {"note": f"Unsupported sequence dtype: {dtype}"}

    lengths = np.asarray(lengths, dtype=np.int64)
    return {
        "fixed_width": raw_width,
        "min": int(lengths.min()),
        "p25": float(np.percentile(lengths, 25)),
        "median": float(np.percentile(lengths, 50)),
        "mean": float(lengths.mean()),
        "p75": float(np.percentile(lengths, 75)),
        "p95": float(np.percentile(lengths, 95)),
        "max": int(lengths.max()),
        "empty_rate": float((lengths == 0).mean()),
    }


def inspect_parquet_file(path: Path) -> Dict[str, Any]:
    """Inspect schema, row count, nulls, and key domain stats of a Parquet file."""
    schema = pl.read_parquet_schema(path)
    lf = pl.scan_parquet(path)
    num_rows = int(lf.select(pl.len()).collect().item())
    null_df = lf.null_count().collect()
    null_counts = {col: int(null_df[col].item()) for col in schema.keys()}

    info: Dict[str, Any] = {
        "file": path.name,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        "num_rows": num_rows,
        "columns": {col: str(dtype) for col, dtype in schema.items()},
        "null_counts": {k: v for k, v in null_counts.items() if v > 0},
    }

    # Inspect label distribution if present
    label_col = _find_col(list(schema.keys()), ["label", "click", "target", "y"])
    if label_col is not None:
        vc = (
            lf.group_by(label_col)
            .len()
            .sort(label_col)
            .collect()
            .to_dict(as_series=False)
        )
        counts = dict(zip(vc[label_col], vc["len"]))
        pos = counts.get(1, counts.get(1.0, 0))
        info["label_balance"] = {
            "column": label_col,
            "counts": {str(k): int(v) for k, v in counts.items()},
            "positive_rate": round(pos / max(num_rows, 1), 6),
        }

    # Inspect sequence length distribution if a sequence column exists
    seq_col = _find_col(list(schema.keys()), ["item_seq", "hist_item_id", "seq"])
    if seq_col is not None:
        seq_series = pl.read_parquet(path, columns=[seq_col])[seq_col]
        info["sequence_stats"] = {
            "column": seq_col,
            **_sequence_stats(seq_series),
        }

    return info


def inspect_item_embeddings(path: Path) -> Dict[str, Any]:
    """Check embedding vector shape, norms, and NaN/Inf integrity."""
    df = pl.read_parquet(path)
    emb_col = None
    for col, dtype in df.schema.items():
        if isinstance(dtype, (pl.List, pl.Array)):
            emb_col = col
            break
    if emb_col is None:
        return {"note": f"No List/Array embedding column found in {df.columns}"}

    series = df[emb_col]
    if isinstance(series.dtype, pl.Array):
        mat = series.to_numpy().astype(np.float32, copy=False)
    else:
        mat = np.stack(series.to_list()).astype(np.float32, copy=False)

    norms = np.linalg.norm(mat, axis=1)
    return {
        "emb_column": emb_col,
        "shape": list(mat.shape),
        "nan_count": int(np.isnan(mat).sum()),
        "inf_count": int(np.isinf(mat).sum()),
        "norm_min": float(norms.min()),
        "norm_mean": float(norms.mean()),
        "norm_max": float(norms.max()),
        "zero_vector_count": int((norms == 0).sum()),
    }


def compute_cold_start_stats(data_dir: Path) -> Dict[str, Any]:
    """Measure item and user cold-start rates across train, valid, test, and item tables."""
    stats: Dict[str, Any] = {}

    def _unique_col(fname: str, candidates: List[str]) -> Optional[np.ndarray]:
        p = data_dir / fname
        if not p.exists():
            return None
        schema = pl.read_parquet_schema(p)
        col = _find_col(list(schema.keys()), candidates)
        if col is None:
            return None
        return (
            pl.scan_parquet(p)
            .select(pl.col(col).unique())
            .collect()[col]
            .to_numpy()
        )

    train_items = _unique_col("train.parquet", ["item_id"])
    valid_items = _unique_col("valid.parquet", ["item_id"])
    test_items = _unique_col("test_unlabeled.parquet", ["item_id"])
    emb_items = _unique_col("item_emb.parquet", ["item_id"])
    info_items = _unique_col("item_info.parquet", ["item_id"])

    def _unseen_rate(target: Optional[np.ndarray], ref: Optional[np.ndarray]) -> Optional[float]:
        if target is None or ref is None or len(target) == 0:
            return None
        unseen = np.setdiff1d(target, ref)
        return round(len(unseen) / len(target), 6)

    stats["unique_items"] = {
        "train": int(len(train_items)) if train_items is not None else None,
        "valid": int(len(valid_items)) if valid_items is not None else None,
        "test": int(len(test_items)) if test_items is not None else None,
        "item_emb": int(len(emb_items)) if emb_items is not None else None,
        "item_info": int(len(info_items)) if info_items is not None else None,
    }
    stats["item_cold_start_rate"] = {
        "valid_unseen_in_train": _unseen_rate(valid_items, train_items),
        "test_unseen_in_train": _unseen_rate(test_items, train_items),
        "train_missing_in_item_emb": _unseen_rate(train_items, emb_items),
        "valid_missing_in_item_emb": _unseen_rate(valid_items, emb_items),
        "test_missing_in_item_emb": _unseen_rate(test_items, emb_items),
    }

    train_users = _unique_col("train.parquet", ["user_id"])
    valid_users = _unique_col("valid.parquet", ["user_id"])
    test_users = _unique_col("test_unlabeled.parquet", ["user_id"])
    if train_users is not None:
        stats["unique_users"] = {
            "train": int(len(train_users)),
            "valid": int(len(valid_users)) if valid_users is not None else None,
            "test": int(len(test_users)) if test_users is not None else None,
        }
        stats["user_cold_start_rate"] = {
            "valid_unseen_in_train": _unseen_rate(valid_users, train_users),
            "test_unseen_in_train": _unseen_rate(test_users, train_users),
        }

    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Polars EDA for MicroLens_1M_x2")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory with Parquet files")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save EDA summary")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir does not exist: {data_dir}")

    discovered = sorted(p.name for p in data_dir.glob("*.parquet"))
    files_to_check = [f for f in EXPECTED_FILES if (data_dir / f).exists()]
    for f in discovered:
        if f not in files_to_check:
            files_to_check.append(f)

    summary: Dict[str, Any] = {
        "data_dir": str(data_dir),
        "parquet_files_found": discovered,
        "files": {},
    }

    print(f"=== MicroLens_1M_x2 EDA ({data_dir}) ===")
    print(f"Parquet files found: {discovered}\n")

    for fname in files_to_check:
        fpath = data_dir / fname
        print(f"--- Inspecting {fname} ---")
        finfo = inspect_parquet_file(fpath)
        if fname == "item_emb.parquet":
            finfo["embedding_stats"] = inspect_item_embeddings(fpath)
        summary["files"][fname] = finfo

        print(f"  Rows: {finfo['num_rows']:,} | Size: {finfo['size_mb']} MB")
        print(f"  Columns: {finfo['columns']}")
        if finfo["null_counts"]:
            print(f"  Nulls: {finfo['null_counts']}")
        if "label_balance" in finfo:
            print(f"  Label balance: {finfo['label_balance']}")
        if "sequence_stats" in finfo:
            print(f"  Sequence stats: {finfo['sequence_stats']}")
        if "embedding_stats" in finfo:
            print(f"  Embedding stats: {finfo['embedding_stats']}")
        print()

    print("--- Cold-Start & Overlap Analysis ---")
    cold_start = compute_cold_start_stats(data_dir)
    summary["cold_start"] = cold_start
    print(json.dumps(cold_start, indent=2))

    out_path = output_dir / "eda_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved EDA summary to {out_path}")


if __name__ == "__main__":
    main()
