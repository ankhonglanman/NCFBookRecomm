# Book-NCF: Neural Collaborative Filtering for Book Recommendation

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end research and production-grade implementation of personalized book recommendation using **Neural Collaborative Filtering (NCF)**, following the seminal paper by Xiangnan He et al. (WWW 2017). Designed for academic and production workflows, this repository provides a complete pipeline from raw data processing, feature transformation, deep neural model training, through to ranking evaluation and real-time inference.

---

## Key Features

- **Modular & Decoupled Architecture**:
  - **Generalized Matrix Factorization (GMF)**: Models linear user-item interactions via element-wise (Hadamard) product.
  - **Multi-Layer Perceptron (MLP)**: Models high-order non-linear latent feature interactions.
  - **Neural Matrix Factorization (NeuMF)**: Fuses GMF and MLP branches, with full support for loading pretrained weights from both standalone branches.
- **Robust Recommendation Preprocessing**:
  - Iterative K-core filtering for users and items to eliminate extreme sparsity.
  - Implicit feedback binarization for ranking tasks.
  - Rigorous **3-Way Leave-One-Out (LOO)** protocol:
    - Uses chronological ordering ($T$, $T-1$, $1 \dots T-2$) when a `timestamp` column exists, or deterministic **Random LOO (`seed=42`)** when `timestamp` is absent (e.g., Goodbooks-10k `ratings.csv`):
    - Held-out interaction $T$ (1 per user): Used strictly for final unbiased **Test Evaluation**.
    - Held-out interaction $T-1$ (1 per user): Used for **Validation & Early Stopping**.
    - Remaining interactions ($1 \dots T-2$): Used for model **Training**.
  - Candidate ranking evaluation sets: **1 Positive Item + 99 Negative Items** per validation/test user.
- **Dynamic Negative Sampling**: Resamples unobserved items on every training epoch to avoid static sample bias and enhance generalization.
- **Standard Ranking Metrics**:
  - **Hit Ratio (HR)** (`HR@K`).
  - **Normalized Discounted Cumulative Gain (NDCG)** (`NDCG@K`).
- **Practical Top-K Inference**: Automatically filters out items the user has already read, scores all unseen candidate books, and annotates recommendations with real metadata from `books.csv`.

---

## Project Structure

```text
book-ncf/
├── configs/
│   └── config.yaml          # Centralized hyperparameters & paths configuration
├── data/
│   ├── raw/                 # Raw Goodbooks-10k 1M subset tracked for local runs (ratings.csv, books.csv)
│   └── processed/           # Processed 1M splits (train.csv, val_negatives.csv, test_negatives.csv, id_mappings.pkl)
├── notebooks/
│   ├── first_train.ipynb        # Colab 6M base training & Learning Rate (LR)-annealed fine-tuning notebook
│   ├── hyper_param_cont.ipynb   # Extended Colab 6M fine-tuning & inference showcase notebook
│   ├── Benchmark.ipynb          # Unified 6-model Colab benchmark (NeuMF vs 5 baselines)
│   └── T12_Benchmark.ipynb      # Baseline T12 Colab benchmark notebook (merged from feature/thanh-ca-baselines)
├── report/
│   ├── main.tex                 # Unified HCMUT LaTeX group report
│   ├── Sections/                # Cover, group report, Book-NCF core sections, conclusion
│   └── Các_phương_pháp_đối_chứng_và_đánh_giáhệ_thống_gợi_ý_sách/  # Baseline comparison section & T12/T13 artifacts
├── reports/                     # Standalone baseline validation CSV reports
├── scripts/
│   ├── generate_sample_data.py  # Synthetic sample data generator for immediate testing
│   ├── goodbook10k_download.py  # Kagglehub download helper for Goodbooks-10k
│   ├── plot_metrics.py          # Script to plot loss and HR/NDCG evaluation curves
│   ├── check_data.py            # Baseline preprocessed data integrity checker
│   ├── check_t06.py             # ItemCosine parity verification script
│   ├── t04_demo.py              # Popularity & Random baseline evaluator script
│   ├── t06_cosine.py            # ItemCosine baseline evaluator script
│   ├── t07_knn.py               # UserKNN baseline evaluator script
│   ├── t08_svd.py               # TruncatedSVD baseline evaluator script
│   └── t12_benchmark.py         # Baseline validation CSV aggregator
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── preprocess.py    # K-core filtering, continuous ID mapping, LOO split
│   │   └── dataset.py       # PyTorch Dataset supporting dynamic negative sampling per epoch
│   ├── models/
│   │   ├── gmf.py           # Standalone GMF branch
│   │   ├── mlp.py           # Standalone MLP branch
│   │   └── neumf.py         # NeuMF ensemble (combines GMF + MLP with pretrained weight loader)
│   ├── engine/
│   │   ├── trainer.py             # Trainer class handling epochs, early stopping, and checkpoints
│   │   ├── evaluator.py           # Batched HR@K and NDCG@K evaluation on test negatives
│   │   └── baseline_evaluator.py  # Shared Top-K ranking evaluator for classical baselines
│   └── utils/
│       ├── seed.py          # Deterministic seed fixing (torch, numpy, random, cudnn)
│       └── logger.py        # Stream/File logging and metric history JSON export
├── tests/
│   ├── test_pipeline.py            # Unit tests verifying forward passes and dataset sampling
│   ├── test_baseline_evaluator.py  # Unit tests for shared baseline ranking evaluator
│   ├── test_t07_knn.py             # Unit tests for UserKNN sparse baseline
│   └── test_t08_svd.py             # Unit tests for TruncatedSVD baseline
├── train.py                 # Command-Line Interface (CLI) entry-point accepting flags and config overrides
├── inference.py             # CLI script generating Top-K book recommendations for a target user
├── requirements.txt         # Pinned dependency packages
├── .gitignore               # Tracks data/raw/* & data/processed/*; ignores checkpoints, logs, and heavy archives
├── AGENT.md                 # Technical guide and conventions for AI Agents and developers
└── README.md                # Project documentation and quick-start guide
```

---

## Model Architecture (NeuMF Framework)

```text
                                  Prediction: y_ui
                                         ▲
                                         │
                             [ Output Layer (Linear + Sigmoid) ]
                                         ▲
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 │                                               │
        [ GMF Element-wise Product ]                     [ MLP Layer 3 ]
                 ▲                                               ▲
          ┌──────┴──────┐                                        │
          │             │                                 [ MLP Layer 2 ]
          │             │                                        ▲
          │             │                                        │
          │             │                                 [ MLP Layer 1 ]
          │             │                                        ▲
          │             │                                 ┌──────┴──────┐
          │             │                                 │ Concatenate │
          │             │                                 └──────┬──────┘
    GMF User Emb   GMF Item Emb                     MLP User Emb   MLP Item Emb
          ▲             ▲                                 ▲             ▲
          │             │                                 │             │
      User ID        Item ID                           User ID       Item ID
```

---

## Setup & Installation

### 1. Create and Activate Virtual Environment
```bash
python -m venv .venv
source .venv/bin/activate    # On Linux/macOS
# .venv\Scripts\activate     # On Windows
```

### 2. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Quick-Start Guide

### Step 1: Prepare Data
Place your raw CSV datasets into `data/raw/`:
- `data/raw/ratings.csv` (contains at least: `user_id`, `book_id`, `rating`, and optionally `timestamp`)
- `data/raw/books.csv` (contains book metadata: `book_id`, `title`, `authors`, etc.)

*(Optional)* If you don't have a dataset yet, you can instantly generate a synthetic sample dataset:
```bash
python scripts/generate_sample_data.py
```

### Step 2: Run Data Preprocessing
Run K-core filtering, index mapping, and LOO split generation:
```bash
python -m src.data.preprocess --config configs/config.yaml
```
Output artifacts are written to `data/processed/`:
- `train.csv`
- `val_negatives.csv`
- `test_negatives.csv`
- `id_mappings.pkl`

### Step 3: Train Models

Train with default configurations from `configs/config.yaml`:
```bash
# Train NeuMF model from scratch
python train.py --config configs/config.yaml --model neumf

# Train standalone GMF branch
python train.py --config configs/config.yaml --model gmf --epochs 15

# Train standalone MLP branch
python train.py --config configs/config.yaml --model mlp --epochs 15
```

To train NeuMF initialized with pretrained weights from standalone GMF and MLP models:
```bash
python train.py --config configs/config.yaml --model neumf \
    --pretrained_gmf checkpoints/gmf_best.pt \
    --pretrained_mlp checkpoints/mlp_best.pt
```

To resume or fine-tune from an existing best checkpoint (with LR decay):
```bash
python train.py --resume checkpoints/best_model.pt --epochs 10 --lr 0.0002
```

### Step 4: Top-K Recommendation Inference
Generate personalized Top-10 book recommendations for any User ID:
```bash
python inference.py --user_id 42 --top_k 10 --checkpoint checkpoints/best_model.pt
```

### Step 5: Plot Training & Metric Curves
```bash
python scripts/plot_metrics.py --history logs/training_history.json --output logs/training_curves.png
```

---

## Experiment Results & Dataset Tiers

Two dataset tiers from **Goodbooks-10k** are used across local and Google Colab workflows (both share the same 10,000 books and 3-Way Random LOO protocol with `seed=42`, 99 negatives per user):

| Tier | Raw Ratings | Users (Post K-core $\ge 5$) | Train / Val / Test Positives | Environment |
| :--- | :---: | :---: | :---: | :--- |
| **Goodbooks-10k 1M Subset** (`data/raw/ratings.csv`) | 981,756 | 35,659 | 859,287 / 35,659 / 35,659 | Local GPU (Quadro T1000) |
| **Goodbooks-10k Full 6M** (`zygmuntz/goodbooks-10k`) | 5,976,479 | 53,424 | 5,869,631 / 53,424 / 53,424 | Google Colab (Tesla T4) |

### 1. NeuMF Training Progression
- **1M Subset Local** (`checkpoints/best_model.pt`, `logs/training_history.json`):
  - Best Validation: `NDCG@10 = 0.5484` (`HR@10 = 0.8080`, `HR@5 = 0.6706`, `NDCG@5 = 0.5038`, `HR@20 = 0.9141`, `NDCG@20 = 0.5754`)
  - Full Test (35,659 users): `HR@5 = 0.6665`, `NDCG@5 = 0.5006`, `HR@10 = 0.8080`, `NDCG@10 = 0.5466`, `HR@20 = 0.9181`, `NDCG@20 = 0.5746`
- **Full 6M Initial Run + LR Annealing** (`notebooks/first_train.ipynb`):
  - Stage 1 (Epochs 1–10/20, `lr=0.002`, `batch_size=2048`): `Val NDCG@10 = 0.4986` (`HR@10 = 0.7652`)
  - Stage 2 (5 epochs, `lr=0.0003`, `batch_size=2048`): `Val NDCG@10 = 0.5849` (`HR@10 = 0.8499`)
  - Full Test (53,424 users): `HR@5 = 0.7166`, `NDCG@5 = 0.5386`, `HR@10 = 0.8510`, `NDCG@10 = 0.5824`, `HR@20 = 0.9388`, `NDCG@20 = 0.6048`
- **Full 6M Extended Fine-Tuning** (`notebooks/hyper_param_cont.ipynb`, unified `checkpoints/best_model_6m.pt`, SHA-256 `f0284104bbdb72ccd0065c6277cdd16d7d3603f3d870396e351d66301c0d87d2`):
  - Resumed with `lr=1e-6`, `batch_size=2048` (Epoch 1):
  - Full Validation (53,424 users): `HR@5 = 0.7540`, `NDCG@5 = 0.5782`, `HR@10 = 0.8722`, `NDCG@10 = 0.6168`, `HR@20 = 0.9477`, `NDCG@20 = 0.6361`
  - Full Test (53,424 users, `T12_neumf_full_eval.csv`): `HR@5 = 0.7515`, `NDCG@5 = 0.5759`, `HR@10 = 0.8717`, `NDCG@10 = 0.6151`, `HR@20 = 0.9494`, `NDCG@20 = 0.6350`

### 2. Unified 6-Model Benchmark (`T12_benchmark_test.csv`)
Evaluated on the same 5,000-user test sample (`seed=42`, 100 candidates/user) using the classical baselines (merged from `feature/thanh-ca-baselines` into `main`, including **User-based K-Nearest Neighbors (UserKNN)** and **Truncated Singular Value Decomposition (TruncatedSVD)**) and the unified `checkpoints/best_model_6m.pt` checkpoint (`Epoch 1`, `Val NDCG@10 = 0.6168`, SHA-256 `f0284104...`):

| Model | HR@5 | NDCG@5 | HR@10 | NDCG@10 | HR@20 | NDCG@20 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NeuMF** | **0.7590** | **0.5847** | **0.8784** | **0.6235** | **0.9516** | **0.6422** |
| **ItemCosine** | 0.7226 | 0.5594 | 0.8490 | 0.6004 | 0.9382 | 0.6232 |
| **TruncatedSVD (d=64)** | 0.7032 | 0.5636 | 0.8232 | 0.6024 | 0.9150 | 0.6258 |
| **UserKNN (k=10)** | 0.6448 | 0.5240 | 0.7152 | 0.5471 | 0.7746 | 0.5621 |
| **Popularity** | 0.4078 | 0.2928 | 0.5318 | 0.3328 | 0.6770 | 0.3695 |
| **Random** | 0.0494 | 0.0296 | 0.0964 | 0.0448 | 0.1944 | 0.0693 |

---

## References & Citations

1. **He, Xiangnan, et al.** "Neural collaborative filtering." *Proceedings of the 26th international conference on world wide web*. 2017.
2. Goodbooks-10k / Book-Crossing Benchmark Datasets.
