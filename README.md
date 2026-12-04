# WWW 2025 MM-CTR Challenge — Multimodal CTR Prediction (`MicroLens_1M_x2`)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Polars](https://img.shields.io/badge/Polars-1.0%2B-CD792C?logo=polars&logoColor=white)](https://pola.rs/)
[![Best Valid AUC](https://img.shields.io/badge/Best%20Valid%20AUC-0.915151-2EA043)](#experimental-progression--ablation-study)
[![Best Valid LogLoss](https://img.shields.io/badge/Best%20Valid%20LogLoss-0.28500-1F6FEB)](#experimental-progression--ablation-study)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A modular, reproducible **PyTorch + Polars** solution for the **WWW 2025 EReL@MIR Multimodal CTR Prediction (MM-CTR) Challenge** (`MicroLens_1M_x2` dataset), developed locally and trained on Google Colab GPUs with Google Drive persistence.

Through systematic EDA, disjoint multimodal representation alignment (**Task 1**), and progressive single-network architecture engineering (**Task 2**), validation performance improved from **`0.712258` AUC** (`0.45430` LogLoss) on our DIN baseline to **`0.915151` AUC** (`0.28500` LogLoss) — a **`+0.2029` AUC** gain.

---

## Table of Contents
- [Competition Constraints & Compliance](#competition-constraints--compliance)
- [Dataset & Key EDA Findings](#dataset--key-eda-findings)
- [Cascaded Architecture Overview](#cascaded-architecture-overview)
- [Experimental Progression & Ablation Study](#experimental-progression--ablation-study)
- [Key Engineering Optimizations](#key-engineering-optimizations)
- [Repository Structure](#repository-structure)
- [Quickstart & Reproducibility (Google Colab / CLI)](#quickstart--reproducibility-google-colab--cli)
- [License & Acknowledgements](#license--acknowledgements)

---

## Competition Constraints & Compliance

This repository strictly follows the **Task 1 & 2 (Cascaded Optimization)** track rules of the WWW 2025 MM-CTR Challenge:

| Rule | Implementation | Status |
|---|---|---|
| **Cascaded & Disjoint Training** | Task 1 (`scripts/train_task1.py`) trains separately without CTR labels and exports `128-d` Parquet embeddings; Task 2 (`scripts/train_task2.py`) loads them frozen (`freeze_item_emb: true`). | Compliant |
| **Task 1 Output Dimension** | Exact `128-d` item embeddings (`Array(Float32, 128)`) for all `91,717` items. | Compliant |
| **Single Neural Network (Task 2)** | One end-to-end PyTorch `nn.Module` per run — no ensembles, no tree models (LightGBM/XGBoost/CatBoost). | Compliant |
| **No External Data** | Uses exclusively the provided `MicroLens_1M_x2` Parquet files. | Compliant |
| **No Pretrained LLMs/VLMs in Task 2** | `txt_emb_BERT` (`768-d`) and `img_emb_CLIPRN50` (`1024-d`) are used strictly in Task 1. | Compliant |
| **Submission Format** | Validated CSV (`ID,Task1&2`) + `.zip` archive covering all `343,025` test rows. | Compliant |
| **Reproducibility & Open Source** | Seeded YAML configs, clean CLI entrypoints, and [MIT License](LICENSE). | Compliant |

---

## Dataset & Key EDA Findings

Running [scripts/eda.py](scripts/eda.py) on `MicroLens_1M_x2` revealed the exact schema and data properties:

| File | Rows | Key Columns | Notes |
|---|---:|---|---|
| `train.parquet` | `6,155,540` | `user_id`, `item_id`, `timestamp`, `hist_seq`, `hist_seq_ts`, `label`, `likes_level`, `views_level` | `900,000` users, `74,745` items, **20.0%** positive rate |
| `valid.parquet` | `340,220` | Same as `train.parquet` | `50,000` users, `46,364` items, **20.0%** positive rate |
| `test_unlabeled.parquet` | `343,025` | Same as `train.parquet` (`label` is null) | `50,000` users, `46,422` items |
| `item_info.parquet` | `91,718` | `item_id`, `item_tags` (`Int64[5]`), `item_emb_d128` (`Float64[128]`) | Includes `item_id = 0` padding row |
| `item_raw_feature.parquet` | `91,717` | `item_id`, `txt_emb_BERT` (`Float32[768]`), `img_emb_CLIPRN50` (`Float32[1024]`), titles, tags, `likes_level`, `views_level` | Raw multimodal features for Task 1 |

### 4 EDA Insights That Guided Our Architecture
1. **100% User Cold-Start:** All `50,000` validation users and `50,000` test users are completely unseen in `train.parquet`. Therefore, **no `user_id` embedding** is used anywhere — user representation is built exclusively from behavioral history (`hist_seq`, `hist_seq_ts`).
2. **99.5% Item Overlap:** Only `0.5%` of validation/test items are unseen in `train.parquet`, making a **Dual-Space** item representation (frozen aligned multimodal embeddings + regularized learnable collaborative ID embeddings) highly effective.
3. **Compact Sequence Length Distribution:** Non-zero `hist_seq` lengths have `min = 4`, `median = 8`, `p75 = 12`, `p95 = 36`, `max = 50`. Setting `max_seq_len = 50` preserves 100% of user history with zero wasted padding compute.
4. **Shared Calendar Window (Mar–Sep 2022):** `train`, `valid`, and `test` are split by `user_id` over the same time window (`1635975994`–`1662984165` sec), allowing temporal recency, session boundaries, and video freshness signals to transfer cleanly.

---

## Cascaded Architecture Overview

```mermaid
flowchart LR
  subgraph T1["Stage 1: Task 1 — Disjoint Multimodal Alignment (No CTR Labels)"]
    RAW["item_raw_feature + item_info<br/>BERT(768) + CLIP(1024) + Base(128) + Tags/Pop"] --> ENC["4-Modality Gated Encoder<br/>+ Regularized Collab Residual"]
    SEQ["855k Train User hist_seq<br/>(Unlabeled, max_len=50)"] --> SAS["2-Layer Causal SASRec<br/>Multi-Position InfoNCE + Cross-Modal Loss"]
    ENC --> SAS
    ENC --> PARQ["item_emb_task1.parquet<br/>(91,717 x 128-d)"]
  end

  subgraph T2["Stage 2: Task 2 — Single End-to-End Neural Network"]
    PARQ -- "Frozen (--emb_path)" --> DUAL["Dual-Space Item Fusion<br/>Frozen MM(128) + ID(96) + Tags + Pop + Freq"]
    DUAL --> BST["Target-Aware BST Transformer<br/>[hist_seq, target] + Session Gaps + Tag Overlap + MM-Sim"]
    BST --> ATT["MH Cross-Attn + DIN + Cosine Stats<br/>+ Video Freshness + LOO Bayesian CTR"]
    ATT --> DCN["Parallel 4-Layer Low-Rank DCN-v2<br/>+ Deep MLP + Pairwise AUC Loss + EMA"]
    DCN --> PRED["prediction.csv & prediction.zip<br/>(343,025 rows: ID,Task1&2)"]
  end
```

### Stage 1 — Task 1 (`MultimodalItemEncoder` + `Task1AlignmentModel`)
- **4-Modality Gated Item Tower:** Projects `txt_emb_BERT (768)`, `img_emb_CLIPRN50 (1024)`, provided `item_emb_d128 (128)`, and metadata (`item_tags`, `likes_level`, `views_level`) into `128-d`, combines them via a learned 4-way softmax modality gate + residual head, and adds a regularized collaborative residual (`collab_dropout = 0.35`) to produce L2-normalized `128-d` embeddings.
- **Disjoint Self-Supervised Training:** Trained strictly on deduplicated, unlabeled user histories (`hist_seq` from `train.parquet`, zero CTR labels) using **2-layer Causal Multi-Position InfoNCE** (with false-negative item masking) + **Cross-Modal Text↔Image Contrastive Loss**.

### Stage 2 — Task 2 (`BSTTransformerDINDCN`)
- **Dual-Space Item Fusion:** Combines frozen Task 1 `128-d` embeddings (projected via `Linear + LayerNorm + GELU`) with learnable collaborative `item_id` embeddings (regularized with `id_dropout = 0.35`, `id_token_mask_prob = 0.15`, and higher `id_weight_decay = 1e-3`), masked-mean `item_tags`, per-item popularity (`likes_level`, `views_level` for both target and history items), and normalized train frequency.
- **Target-Aware BST Transformer:** Appends the candidate `target_item` as the final token (`[hist_seq, target_item]`) with segment embeddings, recency position embeddings, target-to-history time gaps, inter-event session gaps (`hist_seq_ts[i] - hist_seq_ts[i-1]`), per-position tag overlap, and per-position multimodal/ID cosine similarity injection.
- **Multi-Space Attention & Feature Crossing:** Combines **Multi-Head Target Cross-Attention**, **DIN Target Attention**, **Scaled Dot-Product Attention** on both MM and ID spaces, rich cosine similarity statistics (`max`, `mean`, `last`, `recent5`, `top3`), repeat-watch indicators, video freshness (`video_age`, `viral_offset`, `week_bucket`), and leak-free **Leave-One-Out Bayesian Item CTR** inside a **Parallel 4-Layer Low-Rank DCN-v2 + Deep MLP**.
- **Optimization:** `BCEWithLogitsLoss + 0.15 * PairwiseAUCLoss`, step-wise linear warmup + cosine decay, AMP (`fp16`), half-epoch validation, and **EMA (`decay = 0.998`)**.

---

## Experimental Progression & Ablation Study

All models are evaluated on the official user-disjoint validation set (`valid.parquet`: `340,220` rows, `50,000` unseen users — mirroring `test_unlabeled.parquet` in user cold-start, item overlap, and calendar span).

| Phase | Task 1 Embeddings | Task 2 Architecture & Key Additions | Valid AUC | Valid LogLoss | Delta AUC |
|---|---|---|---:|---:|---:|
| **Phase 2** | Default (`item_info.parquet`) | `DIN` baseline (`243k` params, frozen MM emb + likes/views) | `0.712258` | `0.45430` | — |
| **Phase 3** | Default (`item_info.parquet`) | Dual-Space `Transformer + DIN + DCN-v2` (`7.76M` params, learnable ID, tags, time-gap buckets) | `0.847470` | `0.36681` | `+0.135212` |
| **Phase 4** | **Task 1 v1:** BERT + CLIP + Tags InfoNCE (`R@10 = 0.250`) | `TransformerDINDCN v2` (stronger ID regularization, half-epoch checkpointing) | `0.857807` | `0.35548` | `+0.010337` |
| **Phase 5** | **Task 1 v2:** 4-Modality Causal Multi-Pos SASRec | **Target-Aware BST** (`[hist_seq, target]`), tag overlap, history likes/views, item freq, temporal context (`8.73M` params) | `0.888586` | `0.32164` | `+0.030779` |
| **Phase 6** | Task 1 v2 | **BST v4** (`d_model = 192`, 6 heads, MH Cross-Attn, inter-event session gaps, MM-sim injection, EMA, warmup+cosine, `14.99M` params) | `0.889850` | `0.31749` | `+0.001264` |
| **Phase 7** | **Task 1 v3:** Hybrid 4-Modality + Collab Residual (`max_len = 50`) | **BST v5** (`max_seq_len = 50`, video freshness & viral offset, leak-free LOO Bayesian CTR, Pairwise AUC Loss, ID token masking, `15.01M` params) | **`0.915151`** | **`0.28500`** | **`+0.025301`** |

> [!NOTE]
> Full batched inference on `test_unlabeled.parquet` (`343,025` rows) is executed via `scripts/infer_task2.py`, producing verified `prediction.csv` (`343,026` lines with header `ID,Task1&2`) and `prediction.zip` archives saved directly to Google Drive.

---

## Key Engineering Optimizations

- **Colab RAM Efficiency (~2.5 GB peak for 6.15M rows):** Vectorized chunked Polars sequence extraction (`500k` rows/chunk), `int32` item indices, `uint8` log-bucketed temporal arrays, and item lookup tables stored once in GPU buffers (`persistent=False` for raw tables, `persistent=True` for compact train-only item statistics).
- **3–5× Faster Batching (`FastBatchDataLoader`):** Replaces per-row Python `Dataset.__getitem__` loops with vectorized NumPy batch slicing (`batch_size = 4096`), eliminating Colab multiprocessing RAM duplication.
- **Unique-Item Deduplication in Task 1:** Encodes only unique item IDs per batch (`torch.unique`) through the `768-d` BERT + `1024-d` CLIP towers (~5× faster and ~5× lower VRAM).
- **Drive-Safe Atomic Checkpointing:** Writes to `.tmp` before `os.replace` so Google Drive mounts never corrupt `best_model.pt` on Colab idle disconnects.

---

## Repository Structure

```text
├── configs/
│   ├── baseline_din.yaml              # Phase 2: DIN baseline
│   ├── task2_transformer_dcn.yaml     # Phase 3: Dual-Space Transformer + DIN + DCN-v2
│   ├── task1_emb.yaml                 # Phase 4: Task 1 v1 (BERT + CLIP + Tags InfoNCE)
│   ├── task2_transformer_dcn_v2.yaml  # Phase 4b: Regularized Task 2 + half-epoch eval
│   ├── task1_emb_v2.yaml              # Phase 5: Task 1 v2 (4-Modality Causal SASRec)
│   ├── task2_bst_dcn_v3.yaml          # Phase 5b: Target-Aware BST + Domain Features
│   ├── task2_bst_dcn_v4_rank1.yaml    # Phase 6: BST v4 (MH-CrossAttn, Session Gaps, EMA)
│   ├── task1_emb_v3.yaml              # Phase 7: Task 1 v3 (Hybrid 4-Modality + Collab Residual)
│   └── task2_bst_dcn_v5_rank1.yaml    # Phase 7b: BST v5 (Freshness, LOO CTR, Pairwise AUC)
├── notebooks/
│   └── colab_runner.ipynb             # End-to-end Google Colab launcher (Drive, ModelScope, CLI)
├── scripts/
│   ├── eda.py                         # Polars EDA over MicroLens_1M_x2 Parquet files
│   ├── train_task1.py                 # Disjoint Task 1 training & 128-d Parquet export CLI
│   ├── train_task2.py                 # Single-NN Task 2 training CLI (AMP, EMA, Warmup, Pairwise AUC)
│   └── infer_task2.py                 # Batched test inference & ID,Task1&2 submission CLI
├── src/
│   ├── data/
│   │   ├── loader.py                  # Polars Parquet loaders, temporal buckets & LOO item stats
│   │   ├── dataset.py                 # Vectorized FastBatchDataLoader & MMCTRDataset
│   │   └── task1_loader.py            # Task 1 multimodal store & causal sequence batcher
│   ├── models/
│   │   ├── din.py                     # DINModel & TargetAttention
│   │   ├── transformer_din_dcn.py     # TransformerDINDCN, ScaledDotTargetAttention & LowRankCrossNetworkV2
│   │   ├── bst_dcn.py                 # BSTTransformerDINDCN (Target-Aware BST v3/v4/v5)
│   │   ├── task1_encoder.py           # 4-Modality MultimodalItemEncoder & Task1AlignmentModel
│   │   └── factory.py                 # Config-driven Task 2 model factory
│   └── utils/
│       ├── seed.py                    # Deterministic seeding
│       ├── metrics.py                 # ROC-AUC & LogLoss evaluation
│       ├── checkpoint.py              # Atomic Drive-safe checkpoint save/load
│       ├── ema.py                     # Exponential Moving Average (ModelEMA)
│       └── submission.py              # Validated ID,Task1&2 CSV + ZIP generator
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## Quickstart & Reproducibility (Google Colab / CLI)

Open [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb) in Google Colab (T4/L4/A100 GPU) or run the CLI pipeline directly:

```bash
# 1. Install dependencies (preserves Colab's preinstalled CUDA PyTorch)
pip install -r requirements.txt

# 2. Download & unzip MicroLens_1M_x2 from ModelScope
pip install modelscope
modelscope download --dataset reczoo/MicroLens_1M_x2 --local_dir /content/drive/MyDrive/mmctr/MicroLens_1M_x2
unzip -q -o /content/drive/MyDrive/mmctr/MicroLens_1M_x2/MicroLens_1M_x2.zip \
  -d /content/drive/MyDrive/mmctr/MicroLens_1M_x2

# 3. Run EDA
python scripts/eda.py \
  --data_dir /content/drive/MyDrive/mmctr/MicroLens_1M_x2 \
  --output_dir /content/drive/MyDrive/mmctr/outputs/eda

# 4. Stage 1 — Train Disjoint Task 1 v3 & Export 128-d Embeddings
python scripts/train_task1.py \
  --config configs/task1_emb_v3.yaml \
  --data_dir /content/drive/MyDrive/mmctr/MicroLens_1M_x2 \
  --output_dir /content/drive/MyDrive/mmctr/outputs/task1_emb_v3

# 5. Stage 2 — Train Single-NN Task 2 v5 using Task 1 Embeddings
python scripts/train_task2.py \
  --config configs/task2_bst_dcn_v5_rank1.yaml \
  --data_dir /content/drive/MyDrive/mmctr/MicroLens_1M_x2 \
  --output_dir /content/drive/MyDrive/mmctr/outputs/task2_bst_dcn_v5_rank1 \
  --emb_path /content/drive/MyDrive/mmctr/outputs/task1_emb_v3/item_emb_task1.parquet

# 6. Generate & Verify Test Submission (ID,Task1&2)
python scripts/infer_task2.py \
  --config configs/task2_bst_dcn_v5_rank1.yaml \
  --data_dir /content/drive/MyDrive/mmctr/MicroLens_1M_x2 \
  --output_dir /content/drive/MyDrive/mmctr/outputs/task2_bst_dcn_v5_rank1 \
  --checkpoint /content/drive/MyDrive/mmctr/outputs/task2_bst_dcn_v5_rank1/best_model.pt \
  --emb_path /content/drive/MyDrive/mmctr/outputs/task1_emb_v3/item_emb_task1.parquet
```

---

## License & Acknowledgements

- Released under the [MIT License](LICENSE).
- Built for the **WWW 2025 EReL@MIR Multimodal CTR Prediction Challenge** ([Codabench Portal](https://www.codabench.org/competitions/5372/)) using the `reczoo/MicroLens_1M_x2` benchmark dataset ([ModelScope](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2)).
