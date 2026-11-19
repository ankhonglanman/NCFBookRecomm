
"""
T12 - Ranking Benchmark
Compare Random, Popularity, Cosine, KNN, SVD.

Run from project root:
    python -m scripts.t12_benchmark
"""

from pathlib import Path
import numpy as np
import pandas as pd

REPORTS = Path("reports")
EXPECTED_USERS = 5000

METRICS = [
    "hr@5", "ndcg@5",
    "hr@10", "ndcg@10",
    "hr@20", "ndcg@20"
]

COLUMNS = ["model", "dataset", "num_users"] + METRICS


# ==========================================
# 1. LOAD AND VALIDATE RESULTS
# ==========================================

def load_results(filename):

    path = REPORTS / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing: {path}")

    df = pd.read_csv(path)

    missing = set(COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"{filename}: missing columns {missing}"
        )

    if df.empty:
        raise ValueError(f"{filename}: empty CSV")

    # Only compare Validation with Validation
    if not df["dataset"].str.lower().eq(
        "validation"
    ).all():
        raise ValueError(
            f"{filename}: dataset must be Validation"
        )

    if not df["num_users"].eq(EXPECTED_USERS).all():
        raise ValueError(
            f"{filename}: expected 5000 users"
        )

    # Validate metric values
    for metric in METRICS:

        df[metric] = pd.to_numeric(
            df[metric], errors="raise"
        )

        if not (
            np.isfinite(df[metric]).all()
            and df[metric].between(0, 1).all()
        ):
            raise ValueError(
                f"{filename}: invalid {metric}"
            )

    # Basic ranking consistency checks
    for k in [5, 10, 20]:

        if (df[f"ndcg@{k}"] >
                df[f"hr@{k}"] + 1e-9).any():
            raise ValueError(
                f"{filename}: NDCG@{k} > HR@{k}"
            )

    for metric in ["hr", "ndcg"]:
        if (
            (df[f"{metric}@5"] >
             df[f"{metric}@10"] + 1e-9).any()
            or
            (df[f"{metric}@10"] >
             df[f"{metric}@20"] + 1e-9).any()
        ):
            raise ValueError(
                f"{filename}: inconsistent {metric}"
            )

    return df


# ==========================================
# 2. COMPARE THREE SVD CONFIGURATIONS
# ==========================================

print("=== T12: SVD COMPARISON ===")

svd_results = []

for factors in [16, 32, 64]:

    filename = (
        f"t08_svd_k{factors}_5000users.csv"
    )

    df = load_results(filename)

    if len(df) != 1:
        raise ValueError(
            f"{filename}: expected exactly one result"
        )

    if int(df.iloc[0]["factors"]) != factors:
        raise ValueError(
            f"{filename}: incorrect factors"
        )

    svd_results.append(df)

svd_comparison = pd.concat(
    svd_results, ignore_index=True
)

svd_comparison = svd_comparison.sort_values(
    "factors"
)

svd_comparison.to_csv(
    REPORTS / "t12_svd_comparison.csv",
    index=False
)

print(
    svd_comparison[
        ["factors", "hr@10", "ndcg@10",
         "train_time_sec"]
    ].round(4).to_string(index=False)
)

# Select by validation NDCG@10
best_svd = svd_comparison.sort_values(
    ["ndcg@10", "hr@10"],
    ascending=False
).iloc[[0]].copy()

best_factors = int(best_svd.iloc[0]["factors"])

best_svd["model"] = (
    f"TruncatedSVD-{best_factors}"
)

print("\nBest SVD factors:", best_factors)


# ==========================================
# 3. LOAD OTHER BASELINES
# ==========================================

print("\n=== LOADING BASELINE RESULTS ===")

t04 = load_results(
    "t04_baseline_comparison.csv"
)

t06 = load_results(
    "t06_cosine_results.csv"
)

t07 = load_results(
    "t07_knn_results.csv"
)

# Check expected rows
if set(t04["model"]) != {"Random", "Popularity"}:
    raise ValueError(
        "T04 must contain Random and Popularity"
    )

if len(t06) != 1 or len(t07) != 1:
    raise ValueError(
        "T06 and T07 must each contain one result"
    )


# ==========================================
# 4. BUILD COMMON BENCHMARK
# ==========================================

benchmark = pd.concat(
    [t04, t06, t07, best_svd],
    ignore_index=True
)

if benchmark["model"].duplicated().any():
    raise ValueError("Duplicate model names")

benchmark = benchmark.sort_values(
    ["ndcg@10", "hr@10"],
    ascending=False
).reset_index(drop=True)

benchmark.insert(
    0, "rank",
    np.arange(1, len(benchmark) + 1)
)

# Save selected columns
benchmark = benchmark[
    ["rank"] + COLUMNS
]

output_path = (
    REPORTS / "t12_benchmark_validation.csv"
)

benchmark.to_csv(
    output_path,
    index=False
)


# ==========================================
# 5. PRINT FINAL TABLE
# ==========================================

print("\n=== T12 VALIDATION BENCHMARK ===")

print(
    benchmark[
        ["rank", "model", "num_users",
         "hr@5", "hr@10",
         "ndcg@10", "hr@20"]
    ].round(4).to_string(index=False)
)

print("\nBest baseline:")
print(benchmark.iloc[0]["model"])

print("\nSaved:", output_path)
print("Saved: reports/t12_svd_comparison.csv")
print("=== T12 BASELINE BENCHMARK COMPLETED ===")
