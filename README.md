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
│   ├── data_preprocess.ipynb    # One-time Colab 6M download, preprocessing & Drive caching notebook
│   ├── first_train.ipynb        # Colab 6M base training & Learning Rate (LR)-annealed fine-tuning notebook
│   ├── hyper_param_cont.ipynb   # Extended Colab 6M fine-tuning & inference showcase notebook
│   ├── inference.ipynb          # Standalone Colab Top-K recommendation inference notebook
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

The primary model is **NeuMF** (`src/models/neumf.py`), which combines a linear **GMF** branch and a non-linear **MLP** branch with **separate, non-shared embedding tables** before fusing both representations in the final prediction layer. Standalone **GMF** (`src/models/gmf.py`) and **MLP** (`src/models/mlp.py`) architectures are also implemented.

```text
                    Prediction: y_ui in (0, 1)   [shape: (B,)]
                                       ▲
                                       │
                  [ Output Layer: Linear(48 -> 1) + Sigmoid ]
                                       ▲
                                       │
                     [ Fusion Concat: (B, 32 + 16 = 48) ]
                                       ▲
                ┌──────────────────────┴──────────────────────┐
                │                                             │
   [ GMF Element-wise Product ]               [ MLP Block 3: Linear(32 -> 16) ]
   [ phi_gmf: shape (B, 32)   ]               [ + ReLU + Dropout(0.2) -> (B, 16) ]
                ▲                                             ▲
         ┌──────┴──────┐                                      │
         │             │                      [ MLP Block 2: Linear(64 -> 32) ]
         │             │                      [ + ReLU + Dropout(0.2) -> (B, 32) ]
         │             │                                      ▲
         │             │                                      │
         │             │                      [ MLP Block 1: Linear(64 -> 64) ]
         │             │                      [ + ReLU + Dropout(0.2) -> (B, 64) ]
         │             │                                      ▲
         │             │                              ┌───────┴───────┐
         │             │                              │ Concat (B,64) │
         │             │                              └───────┬───────┘
   GMF User Emb   GMF Item Emb                  MLP User Emb     MLP Item Emb
     (B, 32)        (B, 32)                       (B, 32)          (B, 32)
         ▲             ▲                              ▲                ▲
         │             │                              │                │
     User ID        Item ID                        User ID          Item ID
      (B,)           (B,)                           (B,)             (B,)
```

### Mathematical Formulation
Given user index $u$ and book index $i$:

$$\phi^{\mathrm{GMF}} = \mathbf{p}_u^G \odot \mathbf{q}_i^G \in \mathbb{R}^{32}, \qquad \phi^{\mathrm{MLP}} = f_{\mathrm{MLP}}\!\left([\mathbf{p}_u^M;\, \mathbf{q}_i^M]\right) \in \mathbb{R}^{16}$$

$$\hat{y}_{ui} = \sigma\!\left(\mathbf{h}^{\top} [\phi^{\mathrm{GMF}};\, \phi^{\mathrm{MLP}}] + b\right)$$

### NeuMF Layer-by-Layer Specification & Parameter Count
Default hyperparameters from `configs/config.yaml`: `latent_dim_gmf = 32`, `latent_dim_mlp = 32`, `mlp_hidden_dims = [64, 32, 16]`, `dropout = 0.2`. Parameter counts below correspond to **Goodbooks-10k Full 6M** (`53,424` users, `10,000` books):

| Component (`NeuMF`) | PyTorch Layer / Operation | Output Shape | Parameters (Full 6M) |
| :--- | :--- | :---: | ---: |
| `user_embedding_gmf` | `nn.Embedding(53424, 32)` | `(B, 32)` | 1,709,568 |
| `item_embedding_gmf` | `nn.Embedding(10000, 32)` | `(B, 32)` | 320,000 |
| `user_embedding_mlp` | `nn.Embedding(53424, 32)` | `(B, 32)` | 1,709,568 |
| `item_embedding_mlp` | `nn.Embedding(10000, 32)` | `(B, 32)` | 320,000 |
| GMF Interaction | Element-wise (Hadamard) product (`gmf_user * gmf_item`) | `(B, 32)` | 0 |
| MLP Input Concat | `torch.cat([mlp_user, mlp_item], dim=-1)` | `(B, 64)` | 0 |
| `mlp_layers` Block 1 | `nn.Linear(64, 64)` + **Rectified Linear Unit (ReLU)** + `nn.Dropout(p=0.2)` | `(B, 64)` | 4,160 |
| `mlp_layers` Block 2 | `nn.Linear(64, 32)` + `ReLU` + `nn.Dropout(p=0.2)` | `(B, 32)` | 2,080 |
| `mlp_layers` Block 3 | `nn.Linear(32, 16)` + `ReLU` + `nn.Dropout(p=0.2)` | `(B, 16)` | 528 |
| Fusion Concat | `torch.cat([phi_gmf, phi_mlp], dim=-1)` | `(B, 48)` | 0 |
| `affine_output` + `sigmoid` | `nn.Linear(48, 1)` + `nn.Sigmoid()` + `.view(-1)` | `(B,)` | 49 |
| **Total (`NeuMF`, Full 6M)** | | | **4,065,953** |

- Embedding tables account for **4,059,136 / 4,065,953 (99.83%)** of all parameters, while the MLP tower and output layer contribute **6,817** parameters.
- On the **1M local subset** (`35,659` users, `10,000` books), `NeuMF` has **2,928,993** total parameters.

### Standalone Branches
- **GMF (`src/models/gmf.py`)**: Two embedding tables (`latent_dim = 32`), element-wise Hadamard product `(B, 32)` with no hidden layers, no `ReLU`, and no Dropout, followed directly by `nn.Linear(32, 1)` + `nn.Sigmoid()` (**2,029,601** parameters on Full 6M).
- **MLP (`src/models/mlp.py`)**: Two embedding tables (`latent_dim = 32`), concatenation `(B, 64)`, 3 hidden layers `[64, 32, 16]` (each `Linear + ReLU + Dropout(0.2)`), and `nn.Linear(16, 1)` + `nn.Sigmoid()` (**2,036,353** parameters on Full 6M).

### Initialization, Optimization & Pretrained Fusion
- **Weight Initialization**: All `nn.Embedding` weights are initialized from $\mathcal{N}(0, 0.01^2)$; MLP `nn.Linear` weights use Kaiming Normal (`nonlinearity="relu"`) with zero bias; `affine_output` uses Kaiming Uniform (`nonlinearity="sigmoid"`) with zero bias.
- **Loss & Regularization (`src/engine/trainer.py`)**: Trained with **Binary Cross-Entropy (BCE)** loss (`nn.BCELoss()`) over `Sigmoid` outputs using dynamic `1:4` negative sampling per epoch and Adam optimizer (`weight_decay = 1e-5`; `sgd` and `adamw` are also supported). No BatchNorm or LayerNorm is used; regularization relies on `Dropout(p=0.2)` after all 3 MLP hidden layers and L2 weight decay.
- **Pretrained Weight Loading (`NeuMF.load_pretrained_weights`)**: Supports initializing from standalone GMF and MLP checkpoints by copying embedding tables and `mlp_layers`, fusing output weights as $[\alpha\,\mathbf{w}_{\mathrm{GMF}},\, (1 - \alpha)\,\mathbf{w}_{\mathrm{MLP}}]$ (default $\alpha = 0.5$), and averaging output biases $0.5(b_{\mathrm{GMF}} + b_{\mathrm{MLP}})$. In the reported Goodbooks-10k experiments, `NeuMF` is trained end-to-end from scratch and fine-tuned via `--resume` with LR annealing.

### Batch Size (`B`) Across Pipeline Stages
| Stage | Effective `B` | Configuration / Source |
| :--- | :--- | :--- |
| **Training (Local Default)** | `256` pairs | `train.batch_size: 256` in `configs/config.yaml` |
| **Training (Full 6M Colab)** | `2,048` pairs | `--batch_size 2048` in `first_train.ipynb` & `hyper_param_cont.ipynb` |
| **Validation / Test** | `10,000` pairs (`100` users × `100` candidates) | `evaluation.eval_batch_size: 100` flattened in `src/engine/evaluator.py` |
| **Top-K Inference** | `1,024` unseen items | `batch_size = 1024` in `inference.py` |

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
