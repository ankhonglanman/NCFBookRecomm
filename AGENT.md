# AGENT.md: Guidelines for AI Agents & Developers

This document serves as the primary technical reference and operating manual for AI coding agents and human engineers working on the **Book-NCF** codebase.

---

## 1. Project Overview & Architecture Principles

- **Objective**: Neural Collaborative Filtering (NCF) for Top-K book recommendations under implicit feedback.
- **Key References**: Xiangnan He et al. (WWW 2017) *Neural Collaborative Filtering*.
- **Core Design Principles**:
  - **Single Responsibility Principle**: Data processing (`src/data`), model implementations (`src/models`), evaluation and training (`src/engine`), and utilities (`src/utils`) are strictly decoupled.
  - **Reproducibility**: All random seeds across Python, NumPy, and PyTorch (CPU & CUDA) must be controlled via `src/utils/seed.py`.
  - **No Hardcoding**: All hyperparameters, data paths, negative sampling ratios, batch sizes, and thresholds must be declared in `configs/config.yaml` or injected via Command-Line Interface (CLI) arguments in `train.py`.
  - **Batched Operations**: Ranking evaluation (`src/engine/evaluator.py`) and inference (`inference.py`) must be executed in vectorized or batched tensor format to avoid Out-of-Memory (OOM) errors and slow loops.

---

## 2. Directory Layout & Key Responsibilities

```text
├── configs/
│   └── config.yaml          # Single source of truth for all hyperparameters & paths
├── data/
│   ├── raw/                 # Goodbooks-10k 1M subset (ratings.csv, books.csv) tracked in git
│   └── processed/           # Processed 1M splits (train.csv, val_negatives.csv, test_negatives.csv, id_mappings.pkl) tracked in git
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
│   ├── generate_sample_data.py  # Synthetic ratings/books generator for quick pipeline tests
│   ├── goodbook10k_download.py  # Kagglehub downloader for Goodbooks-10k
│   ├── plot_metrics.py          # Training loss and ranking curves plotter
│   ├── check_data.py            # Baseline preprocessed data integrity checker
│   ├── check_t06.py             # ItemCosine parity verification script
│   ├── t04_demo.py              # Popularity & Random baseline evaluator script
│   ├── t06_cosine.py            # ItemCosine baseline evaluator script
│   ├── t07_knn.py               # UserKNN baseline evaluator script
│   ├── t08_svd.py               # TruncatedSVD baseline evaluator script
│   └── t12_benchmark.py         # Baseline validation CSV aggregator
├── src/
│   ├── __init__.py          # Package root
│   ├── data/
│   │   ├── preprocess.py    # K-core filtering, ID mapping, Leave-One-Out (LOO) split
│   │   └── dataset.py       # Dynamic negative sampling PyTorch Dataset
│   ├── models/
│   │   ├── gmf.py           # Generalized Matrix Factorization (GMF) module
│   │   ├── mlp.py           # Multi-Layer Perceptron (MLP) module
│   │   └── neumf.py         # Neural Matrix Factorization (NeuMF) module combining GMF & MLP (+ pretrained loading)
│   ├── engine/
│   │   ├── trainer.py             # Training loop, early stopping, checkpointing
│   │   ├── evaluator.py           # Hit Ratio@K (HR@K), Normalized Discounted Cumulative Gain@K (NDCG@K) metrics on test_negatives
│   │   └── baseline_evaluator.py  # Shared Top-K ranking evaluator for classical baselines
│   └── utils/
│       ├── seed.py          # Deterministic seeding helper
│       └── logger.py        # Stream/File logging & JSON metric history recorder
├── tests/
│   ├── test_pipeline.py            # Unit tests verifying model forward passes and negative sampling
│   ├── test_baseline_evaluator.py  # Unit tests for shared baseline ranking evaluator
│   ├── test_t07_knn.py             # Unit tests for UserKNN sparse baseline
│   └── test_t08_svd.py             # Unit tests for TruncatedSVD baseline
├── train.py                 # CLI entry-point for experiments
├── inference.py             # CLI entry-point for Top-K inference for a target user
├── requirements.txt         # Pinned / minimal required packages
└── .gitignore               # Tracks data/raw/* & data/processed/*; ignores checkpoints, logs, heavy archives
```

---

## 3. Data Flow & Contract Specifications

### 3.1. Raw Input Expectations
- `data/raw/ratings.csv`: Must have at least `user_id`, `book_id`, and `rating`. An optional `timestamp` column will be used for temporal LOO splitting.
- `data/raw/books.csv`: Contains metadata for displaying titles, authors, etc.

### 3.2. Processed Artifacts
- `id_mappings.pkl`: Dictionary holding:
  - `user2idx`: mapping from raw user ID to continuous integer `[0, num_users - 1]`.
  - `idx2user`: inverse mapping.
  - `item2idx`: mapping from raw book ID to continuous integer `[0, num_items - 1]`.
  - `idx2item`: inverse mapping.
  - `num_users`: total distinct users after K-core filtering.
  - `num_items`: total distinct items after K-core filtering.
- `train.py` & split protocol: `DataPreprocessor.leave_one_out_split()` sorts chronologically when `timestamp` exists, and performs deterministic **Random LOO (`seed=42`)** when `timestamp` is absent (e.g., Goodbooks-10k `ratings.csv`):
  - `train.csv`: Training interactions (`user_idx`, `item_idx`, `interaction=1`, interactions $1 \dots T-2$).
  - `val_negatives.csv`: Validation set holding out 1 item per user ($T-1$) paired with 99 negative items (`neg_0` to `neg_98`) for early stopping and hyperparameter tuning.
  - `test_negatives.csv`: Test set holding out 1 item per user ($T$) paired with 99 negative items (`neg_0` to `neg_98`) used strictly for final unbiased reporting.

### 3.3. Dataset Tiers & Baseline Branch
- **Local 1M Subset** (`data/raw/ratings.csv`): 981,756 raw ratings $\rightarrow$ post K-core ($\ge 5$): 35,659 users, 10,000 items (`859,287` train / `35,659` val / `35,659` test).
- **Colab Full 6M** (`zygmuntz/goodbooks-10k`): 5,976,479 raw ratings $\rightarrow$ post K-core ($\ge 5$): 53,424 users, 10,000 items (`5,869,631` train / `53,424` val / `53,424` test). The unified `checkpoints/best_model_6m.pt` (`Epoch 1`, SHA-256 `f0284104...`) achieves Full Val `NDCG@10 = 0.6168`, Full Test (`53,424` users) `HR@10 = 0.8717` / `NDCG@10 = 0.6151`, and leads all 6 models on the unified `5,000`-user Test benchmark (`HR@10 = 0.8784`, `NDCG@10 = 0.6235`).
- **Classical Baselines (Merged from `feature/thanh-ca-baselines`)**: Classical baseline evaluators (`src/engine/baseline_evaluator.py`), scripts (`scripts/t04_demo.py`, `scripts/t06_cosine.py`, `scripts/t07_knn.py`, `scripts/t08_svd.py`, `scripts/t12_benchmark.py`, `scripts/check_data.py`, `scripts/check_t06.py`), unit tests (`tests/test_baseline_evaluator.py`, `tests/test_t07_knn.py`, `tests/test_t08_svd.py`), and validation CSVs (`reports/`) originally developed on `feature/thanh-ca-baselines` (commit `7f0cd20`) are merged into `main`. Note: `notebooks/Benchmark.ipynb` pins commit `3d57c57dd7b75f2bba20847099186c571a594cdb` for reproducible Colab re-evaluation.

---

## 4. Development & Extension Protocols

### Adding a New Model Architecture
1. Implement your model inside `src/models/new_model.py`.
2. Inherit from `torch.nn.Module`.
3. Provide a standard `forward(user_indices: torch.Tensor, item_indices: torch.Tensor) -> torch.Tensor` returning 1D predicted interaction probabilities (shape: `(batch_size,)`).
4. Register the model in `src/models/__init__.py` and in `build_model()` inside `train.py`.
5. Add appropriate hyperparameters in `configs/config.yaml`.

### Modifying Negative Sampling
- Dynamic negative sampling happens inside `NCFDataset.sample_negatives()` before every epoch.
- If implementing popularity-biased or hard negative sampling, modify `NCFDataset` while preserving the return contract: `(user_tensor, item_tensor, label_tensor)`.

### Checkpoint and Experiment Logging
- Models are automatically saved under `checkpoints/best_model.pt` based on the monitored metric (default: `ndcg@10`).
- Experiment logs are appended to `logs/experiment.log`.
- Complete epoch history (Loss, HR@5/10/20, NDCG@5/10/20) is recorded into `logs/training_history.json`.

---

## 5. Standard CLI Commands

```bash
# Run data preprocessing
python -m src.data.preprocess --config configs/config.yaml

# Train NeuMF (From Scratch)
python train.py --config configs/config.yaml --model neumf --epochs 20

# Train GMF
python train.py --config configs/config.yaml --model gmf --epochs 15

# Train MLP
python train.py --config configs/config.yaml --model mlp --epochs 15

# Train NeuMF with Pretrained Weights
python train.py --config configs/config.yaml --model neumf \
    --pretrained_gmf checkpoints/gmf_best.pt \
    --pretrained_mlp checkpoints/mlp_best.pt

# Resume / Fine-tune from an existing checkpoint
python train.py --resume checkpoints/best_model.pt --epochs 10 --lr 0.0002

# Run Top-K Inference for User ID 123
python inference.py --user_id 123 --top_k 10 --checkpoint checkpoints/best_model.pt
```
