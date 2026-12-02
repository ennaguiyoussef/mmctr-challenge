# WWW 2025 MM-CTR Challenge (Never-End Research Phase #2)

Modular PyTorch + Polars repository for the **MM-CTR Challenge** (`MicroLens_1M_x2`).
Developed locally and executed on Google Colab GPUs with Google Drive for datasets and checkpoints.

## Competition Rules
1. **Cascaded & Disjoint:** Task 1 (128-d item embeddings) and Task 2 (CTR model) are trained separately.
2. **Single Neural Network (Task 2):** End-to-end single neural network only — no ensembles, no tree models, no external data, no data augmentation.
3. **Target Metric:** `AUC (Task1&2)` — submission CSV format: `ID,Task1&2`.

## Repository Structure
```text
├── configs/
│   ├── baseline_din.yaml           # Phase 2: DIN baseline config
│   ├── task2_transformer_dcn.yaml  # Phase 3: Dual-Space Transformer + DIN + DCN-v2
│   └── task1_emb.yaml              # Phase 4: Disjoint 128-d embedding alignment
├── notebooks/
│   └── colab_runner.ipynb          # Colab launcher (Drive mount, git pull, CLI runs)
├── scripts/
│   ├── eda.py                      # Polars EDA over MicroLens_1M_x2 parquet files
│   ├── train_task2.py              # Task 2 training CLI
│   └── infer_task2.py              # Task 2 inference & submission CSV CLI
├── src/
│   ├── data/                       # Polars loader + PyTorch Dataset/DataLoader
│   ├── models/                     # PyTorch CTR models (starting with DIN)
│   └── utils/                      # Seed, AUC/LogLoss, checkpointing, submission
├── requirements.txt
└── .gitignore
```

## Quickstart (Google Colab)
```bash
# 1. Run EDA
python scripts/eda.py \
  --data_dir /content/drive/MyDrive/mmctr/MicroLens_1M_x2 \
  --output_dir /content/drive/MyDrive/mmctr/outputs/eda

# 2. Train Task 2 DIN Baseline
python scripts/train_task2.py \
  --config configs/baseline_din.yaml \
  --data_dir /content/drive/MyDrive/mmctr/MicroLens_1M_x2 \
  --output_dir /content/drive/MyDrive/mmctr/outputs/din_baseline

# 3. Generate Codabench Submission
python scripts/infer_task2.py \
  --config configs/baseline_din.yaml \
  --data_dir /content/drive/MyDrive/mmctr/MicroLens_1M_x2 \
  --output_dir /content/drive/MyDrive/mmctr/outputs/din_baseline \
  --checkpoint /content/drive/MyDrive/mmctr/outputs/din_baseline/best_model.pt
```
