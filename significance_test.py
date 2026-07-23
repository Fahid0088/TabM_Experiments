"""
Paired significance test: each activation vs ReLU, per dataset, per metric.
Uses per-seed results from tabm_multiseed/per_run_metrics.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from scipy import stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("New_Experiments_Results/tabm_multiseed/per_run_metrics.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("New_Experiments_Results/significance_tests/significance_results.csv"),
    )
    parser.add_argument("--baseline-activation", default="relu")
    parser.add_argument("--metrics", nargs="+", default=["accuracy", "f1_score", "roc_auc"])
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)
    rows = []
    for dataset in df["dataset"].unique():
        base = df[
            (df["dataset"] == dataset) & (df["activation"] == args.baseline_activation)
        ].sort_values("seed")
        for activation in df["activation"].unique():
            if activation == args.baseline_activation:
                continue
            comp = df[(df["dataset"] == dataset) & (df["activation"] == activation)].sort_values(
                "seed"
            )
            if len(comp) != len(base) or len(base) == 0:
                continue
            for metric in args.metrics:
                b_vals = base[metric].values
                c_vals = comp[metric].values
                if len(b_vals) < 2:
                    t_stat, p_val = float("nan"), float("nan")
                elif len(set(b_vals)) == 1 and len(set(c_vals)) == 1 and b_vals[0] == c_vals[0]:
                    t_stat, p_val = 0.0, 1.0
                else:
                    try:
                        t_stat, p_val = stats.ttest_rel(c_vals, b_vals)
                    except Exception:
                        t_stat, p_val = float("nan"), float("nan")
                rows.append(
                    {
                        "dataset": dataset,
                        "activation": activation,
                        "baseline": args.baseline_activation,
                        "metric": metric,
                        "mean_diff": c_vals.mean() - b_vals.mean(),
                        "t_stat": t_stat,
                        "p_value": p_val,
                        "significant_at_0.05": bool(p_val < 0.05)
                        if pd.notna(p_val)
                        else False,
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(args.output, index=False)
    print(f"Saved {len(out)} significance test rows to {args.output}")


if __name__ == "__main__":
    main()
