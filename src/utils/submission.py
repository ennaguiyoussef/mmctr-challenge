from pathlib import Path
import zipfile

import numpy as np
import polars as pl


def generate_submission(
    ids: np.ndarray,
    preds: np.ndarray,
    output_path: str | Path,
    create_zip: bool = True,
) -> Path:
    """Validate predictions and write Codabench CSV with columns `ID,Task1&2`."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ids_arr = np.asarray(ids)
    preds_arr = np.asarray(preds, dtype=np.float64)

    if len(ids_arr) != len(preds_arr):
        raise ValueError(f"Length mismatch: {len(ids_arr)} IDs vs {len(preds_arr)} predictions.")
    if np.isnan(preds_arr).any() or np.isinf(preds_arr).any():
        raise ValueError("Predictions contain NaN or Inf values.")

    preds_arr = np.clip(preds_arr, 0.0, 1.0)

    df = pl.DataFrame({"ID": ids_arr, "Task1&2": preds_arr})
    df.write_csv(output_path)

    if create_zip:
        zip_path = output_path.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(output_path, arcname=output_path.name)

    return output_path
