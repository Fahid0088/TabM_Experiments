"""
Baseline comparison: TabM vs XGBoost / LightGBM.
Uses the same data loading / split / preprocessing logic as run_experiments.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tabm_project.data import SELECTED_DATASETS, load_and_prepare_dataset  # noqa: E402


def evaluate(y_true, y_pred, y_proba, n_classes):
    avg = "binary" if n_classes == 2 else "macro"
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=avg, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average=avg, zero_division=0),
    }
    try:
        if n_classes == 2:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba[:, 1])
        else:
            metrics["roc_auc"] = roc_auc_score(
                y_true, y_proba, multi_class="ovr", average="macro"
            )
    except ValueError:
        metrics["roc_auc"] = float("nan")
    return metrics


def run_model(model_name, model_ctor, ds, seed):
    t0 = time.time()
    model = model_ctor(seed)
    model.fit(ds.x_train, ds.y_train)
    train_time = time.time() - t0
    y_pred = model.predict(ds.x_test)
    y_proba = model.predict_proba(ds.x_test)
    metrics = evaluate(ds.y_test, y_pred, y_proba, ds.n_classes)
    metrics["training_time"] = train_time
    metrics["model"] = model_name
    metrics["seed"] = seed
    metrics["dataset"] = ds.name
    metrics["dataset_display_name"] = ds.display_name
    return metrics


def xgb_ctor(seed):
    return XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
        verbosity=0,
    )


def lgbm_ctor(seed):
    return LGBMClassifier(
        n_estimators=300,
        max_depth=-1,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def log_error(log_path: Path, message: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as error_log:
        error_log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")
        error_log.write(traceback.format_exc())
        error_log.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets", nargs="+", default=list(SELECTED_DATASETS), choices=sorted(SELECTED_DATASETS)
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--wine-quality-threshold", type=int, default=6)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("New_Experiments_Results/baselines/baseline_results.json"),
    )
    parser.add_argument(
        "--error-log", type=Path, default=Path("New_Experiments_Results/logs/errors.log")
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    all_results = []
    attempted = 0
    failures = []

    for dataset_name in args.datasets:
        for seed in args.seeds:
            print(f"Dataset={dataset_name} seed={seed}")
            try:
                ds = load_and_prepare_dataset(
                    dataset_name=dataset_name,
                    seed=seed,
                    data_dir=args.data_dir,
                    dataset_overrides=None,
                    wine_quality_threshold=args.wine_quality_threshold,
                )
            except Exception as exc:
                message = f"Baseline dataset preparation failed ({dataset_name} seed={seed}): {exc}"
                print(f"  [WARN] {message}")
                log_error(args.error_log, message)
                failures.append(message)
                continue
            for name, ctor in [("xgboost", xgb_ctor), ("lightgbm", lgbm_ctor)]:
                attempted += 1
                try:
                    res = run_model(name, ctor, ds, seed)
                    all_results.append(res)
                    print(
                        f"  {name}: acc={res['accuracy']:.4f} f1={res['f1_score']:.4f} "
                        f"auc={res['roc_auc']:.4f} time={res['training_time']:.2f}s"
                    )
                except Exception as exc:
                    message = f"Baseline run failed ({dataset_name} {name} seed={seed}): {exc}"
                    print(f"  [WARN] {message}")
                    log_error(args.error_log, message)
                    failures.append(message)

    with args.output.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    if all_results:
        df = pd.DataFrame(all_results)
        agg = (
            df.groupby(["dataset", "dataset_display_name", "model"])
            .agg(
                accuracy_mean=("accuracy", "mean"),
                accuracy_std=("accuracy", "std"),
                precision_mean=("precision", "mean"),
                precision_std=("precision", "std"),
                recall_mean=("recall", "mean"),
                recall_std=("recall", "std"),
                f1_mean=("f1_score", "mean"),
                f1_std=("f1_score", "std"),
                roc_auc_mean=("roc_auc", "mean"),
                roc_auc_std=("roc_auc", "std"),
                time_mean=("training_time", "mean"),
            )
            .reset_index()
            .fillna(0.0)
        )
        agg_path = args.output.parent / "baseline_summary.csv"
        agg.to_csv(agg_path, index=False)
        print(f"\nSaved summary to {agg_path}")
    else:
        print("\nNo successful baseline runs; summary was not generated.")

    print(f"Completed {len(all_results)}/{attempted} baseline runs successfully.")
    if failures:
        print(f"{len(failures)} baseline failure(s) were logged to {args.error_log}")
    print(f"Saved raw results to {args.output}")


if __name__ == "__main__":
    main()
