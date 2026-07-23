from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


RESULTS_DIR = Path("New_Experiments_Results")
TABM_SUMMARY = RESULTS_DIR / "tabm_multiseed" / "summary_metrics_grouped.csv"
BASELINE_SUMMARY = RESULTS_DIR / "baselines" / "baseline_summary.csv"
TABLE_DIR = RESULTS_DIR / "tables"

DATASET_ORDER = [
    ("adult_income", "Adult Income"),
    ("bank_marketing", "Bank Marketing"),
    ("breast_cancer_wisconsin", "Breast Cancer Wisconsin"),
    ("credit_card_default", "Credit Card Default"),
    ("give_me_some_credit", "Give Me Some Credit"),
    ("home_credit", "Home Credit Default Risk"),
    ("iris", "Iris"),
    ("otto_group", "Otto Group Product Classification"),
    ("santander_customer", "Santander Customer Transaction"),
    ("wine_quality", "Wine Quality"),
]

METRICS = [
    ("accuracy", "Acc"),
    ("precision", "Prec"),
    ("recall", "Rec"),
    ("f1_score", "F1"),
    ("roc_auc", "AUC"),
]


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def fmt(mean: float, std: float) -> str:
    return f"{mean:.4f} ± {std:.4f}"


def metric_std(row: pd.Series, metric: str) -> float:
    return float(row.get(f"{metric}_std", 0.0))


def validate_datasets(df: pd.DataFrame) -> None:
    expected = {name for name, _ in DATASET_ORDER}
    actual = set(df["dataset"].unique())
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        raise ValueError(f"Dataset mismatch. Missing={missing}, extra={extra}")
    counts = df.groupby("dataset")["activation"].nunique()
    bad_counts = counts[counts != counts.iloc[0]]
    if not bad_counts.empty:
        raise ValueError(f"Inconsistent activation counts: {bad_counts.to_dict()}")


def write_dataset_tables(df: pd.DataFrame) -> None:
    for offset, (dataset, display_name) in enumerate(DATASET_ORDER, start=3):
        subset = df[df["dataset"] == dataset].copy()
        if subset.empty:
            raise ValueError(f"No rows found for {display_name}")
        subset = subset.sort_values("accuracy", ascending=False)

        rows = []
        for _, row in subset.iterrows():
            out_row = {"Activation": row["activation"]}
            for metric, label in METRICS:
                out_row[f"{label} (mean+/-std)"] = fmt(row[metric], metric_std(row, metric))
            out_row["Time (mean, s)"] = f"{row['training_time']:.2f}"
            rows.append(out_row)

        table = pd.DataFrame(rows)
        stem = f"table_{offset:02d}_{slugify(display_name)}"
        csv_path = TABLE_DIR / f"{stem}.csv"
        md_path = TABLE_DIR / f"{stem}.md"
        table.to_csv(csv_path, index=False)
        md_path.write_text(table.to_markdown(index=False), encoding="utf-8")

        best = {
            "table_number": offset,
            "dataset": dataset,
            "dataset_display_name": display_name,
            "best_by_metric": {
                label: subset.sort_values(metric, ascending=False).iloc[0]["activation"]
                for metric, label in METRICS
            },
            "fastest_activation": subset.sort_values("training_time", ascending=True).iloc[0][
                "activation"
            ],
        }
        (TABLE_DIR / f"{stem}_best.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
        print(f"Wrote Table {offset}: {csv_path}")


def write_best_per_dataset(df: pd.DataFrame) -> None:
    rows = []
    for dataset, display_name in DATASET_ORDER:
        subset = df[df["dataset"] == dataset]
        row = {"Dataset": display_name}
        for metric, label in METRICS:
            best = subset.sort_values(metric, ascending=False).iloc[0]
            row[label] = f"{best['activation']} ({best[metric]:.4f})"
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "table_02_best_per_dataset_per_metric.csv", index=False)
    (TABLE_DIR / "table_02_best_per_dataset_per_metric.md").write_text(
        out.to_markdown(index=False), encoding="utf-8"
    )
    print("Wrote Table II best-per-dataset summary")


def write_baseline_comparison(tabm: pd.DataFrame) -> None:
    if not BASELINE_SUMMARY.exists():
        print(f"Baseline summary missing; skipped {BASELINE_SUMMARY}")
        return
    baselines = pd.read_csv(BASELINE_SUMMARY)
    rows = []
    for dataset, display_name in DATASET_ORDER:
        tabm_subset = tabm[tabm["dataset"] == dataset]
        baseline_subset = baselines[baselines["dataset"] == dataset]
        row = {"Dataset": display_name}
        for metric, label in [("accuracy", "Acc"), ("f1_score", "F1"), ("roc_auc", "AUC")]:
            best_tabm = tabm_subset.sort_values(metric, ascending=False).iloc[0]
            row[f"Best TabM {label}"] = (
                f"{best_tabm['activation']} {fmt(best_tabm[metric], metric_std(best_tabm, metric))}"
            )
            for model in ["xgboost", "lightgbm"]:
                model_row = baseline_subset[baseline_subset["model"] == model]
                if model_row.empty:
                    row[f"{model} {label}"] = ""
                    continue
                model_row = model_row.iloc[0]
                row[f"{model} {label}"] = fmt(
                    model_row[f"{metric if metric != 'f1_score' else 'f1'}_mean"],
                    model_row[f"{metric if metric != 'f1_score' else 'f1'}_std"],
                )
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLE_DIR / "table_baselines_vs_tabm.csv", index=False)
    (TABLE_DIR / "table_baselines_vs_tabm.md").write_text(
        out.to_markdown(index=False), encoding="utf-8"
    )
    print("Wrote baseline-vs-TabM table")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TABM_SUMMARY)
    validate_datasets(df)
    write_best_per_dataset(df)
    write_dataset_tables(df)
    write_baseline_comparison(df)


if __name__ == "__main__":
    main()
