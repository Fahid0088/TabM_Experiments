from __future__ import annotations

import json
import random
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from tabm_project.data import DATASET_SPECS, PreparedDataset, load_and_prepare_dataset
from tabm_project.metrics import compute_classification_metrics
from tabm_project.model import TabMClassifier
from tabm_project.plots import (
    save_confusion_matrix_plot,
    save_heatmap,
    save_metric_plot,
    save_roc_plot,
    save_training_time_plot,
)


@dataclass(frozen=True)
class ExperimentConfig:
    datasets: list[str]
    activations: list[str]
    seeds: list[int]
    data_dir: Path
    dataset_config: Path | None
    wine_quality_threshold: int
    epochs: int
    patience: int
    grad_tol: float
    grad_patience: int
    batch_size: int
    lr: float
    weight_decay: float
    hidden_dim: int
    n_blocks: int
    dropout: float
    k: int
    device: str
    output_dir: Path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def load_dataset_overrides(
    path: Path | None,
) -> Mapping[str, Mapping[str, object]] | None:
    if path is None:
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Dataset config must be a JSON object mapping dataset names to overrides.")
    return {str(key): value for key, value in raw.items()}


def build_dataloader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def evaluate_model(
    model: TabMClassifier,
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> dict[str, object]:
    model.eval()
    probabilities = []
    with torch.no_grad():
        loader = build_dataloader(x, y, batch_size=batch_size, shuffle=False)
        for features, _ in loader:
            features = features.to(device)
            logits = model(features)
            # Replace NaN/Inf logits with zeros before softmax
            logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)
            probs = torch.softmax(logits, dim=-1)
            probabilities.append(probs.cpu().numpy())
    stacked_probabilities = np.concatenate(probabilities, axis=0)
    return compute_classification_metrics(y, stacked_probabilities)


def compute_grad_norm(model: nn.Module) -> float:
    total_norm = 0.0
    for param in model.parameters():
        if param.grad is None:
            continue
        param_norm = param.grad.detach().data.norm(2).item()
        total_norm += param_norm ** 2
    return float(total_norm ** 0.5)


def train_one_run(
    prepared: PreparedDataset,
    activation: str,
    seed: int,
    config: ExperimentConfig,
    device: torch.device,
) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    set_seed(seed)
    model = TabMClassifier(
        input_dim=prepared.input_dim,
        hidden_dim=config.hidden_dim,
        n_classes=prepared.n_classes,
        n_blocks=config.n_blocks,
        k=config.k,
        activation=activation,
        dropout=config.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()
    train_loader = build_dataloader(
        prepared.x_train,
        prepared.y_train,
        batch_size=config.batch_size,
        shuffle=True,
    )

    best_state = None
    best_score = float("-inf")
    best_epoch = -1
    bad_epochs = 0
    grad_bad_epochs = 0
    start_time = time.perf_counter()
    stop_reason = "max_epochs"

    epoch_bar = tqdm(range(config.epochs), desc="  Epochs", leave=False, unit="ep")
    for epoch in epoch_bar:
        model.train()
        epoch_grad_norms: list[float] = []
        nan_detected = False
        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            repeated_targets = targets.unsqueeze(1).expand(-1, config.k).reshape(-1)
            loss = criterion(logits.reshape(-1, prepared.n_classes), repeated_targets)

            if not torch.isfinite(loss):
                nan_detected = True
                break

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            epoch_grad_norms.append(compute_grad_norm(model))
            optimizer.step()

        if nan_detected:
            stop_reason = "nan_detected"
            break

        avg_grad_norm = float(np.mean(epoch_grad_norms)) if epoch_grad_norms else 0.0
        validation_metrics = evaluate_model(
            model,
            prepared.x_val,
            prepared.y_val,
            config.batch_size,
            device,
        )
        validation_score = float(validation_metrics["roc_auc"])
        epoch_bar.set_postfix(val_auc=f"{validation_score:.4f}", grad=f"{avg_grad_norm:.2e}")
        if validation_score > best_score:
            best_score = validation_score
            best_epoch = epoch
            bad_epochs = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            bad_epochs += 1
            if bad_epochs >= config.patience:
                stop_reason = "val_patience"
                break

        if avg_grad_norm < config.grad_tol:
            grad_bad_epochs += 1
        else:
            grad_bad_epochs = 0
        if grad_bad_epochs >= config.grad_patience:
            stop_reason = "grad_converged"
            break

    epoch_bar.close()
    training_time = time.perf_counter() - start_time
    if best_state is None:
        # Training never produced a valid checkpoint (e.g. NaN on first epoch).
        # Return the current (possibly broken) model and let metrics handle it.
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        best_epoch = 0
    model.load_state_dict(best_state)

    test_metrics = evaluate_model(
        model,
        prepared.x_test,
        prepared.y_test,
        config.batch_size,
        device,
    )
    result = {
        "dataset": prepared.name,
        "dataset_display_name": prepared.display_name,
        "task_type": prepared.task_type,
        "activation": activation,
        "seed": seed,
        "best_epoch": best_epoch + 1,
        "training_time": training_time,
        "stop_reason": stop_reason,
        "grad_tol": config.grad_tol,
        "grad_patience": config.grad_patience,
        "class_names": prepared.class_names,
        **{
            key: value
            for key, value in test_metrics.items()
            if key not in {"confusion_matrix", "y_pred", "avg_probabilities"}
        },
        "confusion_matrix": test_metrics["confusion_matrix"],
        "y_true": prepared.y_test,
        "y_pred": test_metrics["y_pred"],
        "avg_probabilities": test_metrics["avg_probabilities"],
    }
    return result, best_state


def save_model_artifacts(
    run_result: dict[str, object],
    model_state: dict[str, torch.Tensor],
    config: ExperimentConfig,
) -> None:
    model_dir = config.output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    base_name = (
        f"{run_result['dataset']}__{run_result['activation']}__seed{run_result['seed']}"
    )
    model_path = model_dir / f"{base_name}.pt"
    torch.save(
        {
            "state_dict": model_state,
            "input_dim": run_result.get("input_dim"),
            "n_classes": run_result.get("n_classes"),
            "class_names": run_result.get("class_names"),
            "activation": run_result.get("activation"),
            "k": config.k,
            "hidden_dim": config.hidden_dim,
            "n_blocks": config.n_blocks,
            "dropout": config.dropout,
        },
        model_path,
    )


def write_run_artifacts(run_result: dict[str, object], output_dir: Path) -> None:
    prediction_dir = output_dir / "predictions"
    metrics_dir = output_dir / "metrics"
    plots_dir = output_dir / "plots" / "per_run"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    base_name = (
        f"{run_result['dataset']}__{run_result['activation']}__seed{run_result['seed']}"
    )
    probabilities = np.asarray(run_result["avg_probabilities"])
    predictions = pd.DataFrame(probabilities)
    predictions.insert(0, "y_pred", np.asarray(run_result["y_pred"]))
    predictions.insert(0, "y_true", np.asarray(run_result["y_true"]))
    predictions.to_csv(prediction_dir / f"{base_name}.csv", index=False)

    metrics_payload = {
        "dataset": run_result["dataset"],
        "dataset_display_name": run_result["dataset_display_name"],
        "task_type": run_result["task_type"],
        "activation": run_result["activation"],
        "seed": run_result["seed"],
        "accuracy": run_result["accuracy"],
        "precision": run_result["precision"],
        "recall": run_result["recall"],
        "f1_score": run_result["f1_score"],
        "roc_auc": run_result["roc_auc"],
        "training_time": run_result["training_time"],
        "best_epoch": run_result["best_epoch"],
        "stop_reason": run_result["stop_reason"],
        "grad_tol": run_result["grad_tol"],
        "grad_patience": run_result["grad_patience"],
        "confusion_matrix": np.asarray(run_result["confusion_matrix"]).tolist(),
    }
    (metrics_dir / f"{base_name}.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )

    save_confusion_matrix_plot(
        np.asarray(run_result["confusion_matrix"]),
        list(run_result["class_names"]),
        f"Confusion Matrix: {run_result['dataset']} - {run_result['activation']}",
        plots_dir / f"{base_name}__confusion_matrix.png",
    )
    save_roc_plot(
        np.asarray(run_result["y_true"]),
        np.asarray(run_result["avg_probabilities"]),
        list(run_result["class_names"]),
        f"ROC Curve: {run_result['dataset']} - {run_result['activation']}",
        plots_dir / f"{base_name}__roc_curve.png",
    )


def summarise_results(results: list[dict[str, object]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for result in results:
        rows.append(
            {
                "dataset": result["dataset"],
                "dataset_display_name": result["dataset_display_name"],
                "task_type": result["task_type"],
                "activation": result["activation"],
                "seed": result["seed"],
                "accuracy": result["accuracy"],
                "precision": result["precision"],
                "recall": result["recall"],
                "f1_score": result["f1_score"],
                "roc_auc": result["roc_auc"],
                "training_time": result["training_time"],
                "best_epoch": result["best_epoch"],
            }
        )
    per_run_df = pd.DataFrame(rows)
    grouped_df = (
        per_run_df.groupby(["dataset", "dataset_display_name", "task_type", "activation"])
        .agg(
            accuracy=("accuracy", "mean"),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            f1_score=("f1_score", "mean"),
            roc_auc=("roc_auc", "mean"),
            training_time=("training_time", "mean"),
            best_epoch=("best_epoch", "mean"),
            accuracy_std=("accuracy", "std"),
            precision_std=("precision", "std"),
            recall_std=("recall", "std"),
            f1_score_std=("f1_score", "std"),
            roc_auc_std=("roc_auc", "std"),
            training_time_std=("training_time", "std"),
        )
        .reset_index()
        .fillna(0.0)
    )
    return per_run_df, grouped_df


def save_best_model_artifacts(
    results: list[dict[str, object]],
    summary_df: pd.DataFrame,
    output_dir: Path,
) -> None:
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    for dataset_name, dataset_summary in summary_df.groupby("dataset"):
        best_row = dataset_summary.sort_values("f1_score", ascending=False).iloc[0]
        best_activation = best_row["activation"]
        candidate_results = [
            result
            for result in results
            if result["dataset"] == dataset_name and result["activation"] == best_activation
        ]
        best_result = max(candidate_results, key=lambda result: float(result["f1_score"]))
        title_base = f"{dataset_name} - {best_activation}"
        save_confusion_matrix_plot(
            np.asarray(best_result["confusion_matrix"]),
            list(best_result["class_names"]),
            f"Confusion Matrix: {title_base}",
            plots_dir / f"{dataset_name}__{best_activation}__confusion_matrix.png",
        )
        save_roc_plot(
            np.asarray(best_result["y_true"]),
            np.asarray(best_result["avg_probabilities"]),
            list(best_result["class_names"]),
            f"ROC Curve: {title_base}",
            plots_dir / f"{dataset_name}__{best_activation}__roc_curve.png",
        )


def load_existing_run_metrics(config: ExperimentConfig) -> list[dict[str, object]]:
    metrics_dir = config.output_dir / "metrics"
    if not metrics_dir.exists():
        return []
    requested_datasets = set(config.datasets)
    requested_activations = set(config.activations)
    requested_seeds = set(config.seeds)
    existing = []
    for metrics_path in metrics_dir.glob("*.json"):
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        if (
            payload.get("dataset") in requested_datasets
            and payload.get("activation") in requested_activations
            and payload.get("seed") in requested_seeds
        ):
            payload["_loaded_from_existing_metrics"] = True
            existing.append(payload)
    return existing


def run_experiments(config: ExperimentConfig) -> None:
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    error_log_path = output_dir.parent / "logs" / "errors.log"
    error_log_path.parent.mkdir(parents=True, exist_ok=True)
    device = resolve_device(config.device)
    dataset_overrides = load_dataset_overrides(config.dataset_config)
    overall_start = time.perf_counter()

    print("=" * 60)
    print("TabM Activation-Function Comparison Study")
    print("=" * 60)
    print(f"  Datasets    : {', '.join(config.datasets)}")
    print(f"  Activations : {', '.join(config.activations)}")
    print(f"  Seeds       : {config.seeds}")
    print(f"  Epochs      : {config.epochs}  |  Patience: {config.patience}")
    print(f"  Batch size  : {config.batch_size}  |  LR: {config.lr}")
    print(f"  Hidden dim  : {config.hidden_dim}  |  Blocks: {config.n_blocks}")
    print(f"  Dropout     : {config.dropout}  |  k: {config.k}")
    print(f"  Device      : {device}")
    print(f"  Output dir  : {config.output_dir}")
    print("=" * 60)

    prepared_by_dataset_seed: dict[tuple[str, int], PreparedDataset] = {}
    results: list[dict[str, object]] = load_existing_run_metrics(config)
    completed_run_keys = {
        (str(result["dataset"]), str(result["activation"]), int(result["seed"]))
        for result in results
    }
    if results:
        print(f"Loaded {len(results)} existing completed run metric file(s); resuming missing runs.")
    failed_dataset_seeds: set[tuple[str, int]] = set()

    for dataset_name in config.datasets:
        if dataset_name not in DATASET_SPECS:
            raise KeyError(f"Unknown dataset: {dataset_name}")
        for seed in config.seeds:
            print(f"Preparing dataset={dataset_name} seed={seed}")
            try:
                prepared_by_dataset_seed[(dataset_name, seed)] = load_and_prepare_dataset(
                    dataset_name=dataset_name,
                    seed=seed,
                    data_dir=config.data_dir,
                    dataset_overrides=dataset_overrides,
                    wine_quality_threshold=config.wine_quality_threshold,
                )
            except Exception as exc:
                label = f"{dataset_name} | dataset_prepare | seed={seed}"
                message = f"Dataset preparation failed ({label}): {exc}"
                print(f"  [WARN] {message}")
                with error_log_path.open("a", encoding="utf-8") as error_log:
                    error_log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")
                    error_log.write(traceback.format_exc())
                    error_log.write("\n")
                failed_dataset_seeds.add((dataset_name, seed))

    total_runs = len(config.datasets) * len(config.activations) * len(config.seeds)
    run_bar = tqdm(total=total_runs, desc="Experiments", unit="run")
    failed_runs: list[str] = []

    for dataset_name in config.datasets:
        for activation in config.activations:
            for seed in config.seeds:
                run_label = f"{dataset_name} | {activation} | seed={seed}"
                run_bar.set_description(f"Experiments [{run_label}]")
                try:
                    if (dataset_name, activation, seed) in completed_run_keys:
                        tqdm.write(f"  [SKIP] Existing metrics found ({run_label})")
                        run_bar.update(1)
                        continue
                    if (dataset_name, seed) in failed_dataset_seeds:
                        raise RuntimeError(
                            "Skipped because dataset preparation failed for this dataset/seed."
                        )
                    prepared = prepared_by_dataset_seed[(dataset_name, seed)]
                    result, best_state = train_one_run(prepared, activation, seed, config, device)
                    result["input_dim"] = prepared.input_dim
                    result["n_classes"] = prepared.n_classes
                    results.append(result)
                    completed_run_keys.add((dataset_name, activation, seed))
                    save_model_artifacts(result, best_state, config)
                    write_run_artifacts(result, output_dir)
                except Exception as exc:
                    tqdm.write(f"  [WARN] Run failed ({run_label}): {exc}")
                    with error_log_path.open("a", encoding="utf-8") as error_log:
                        error_log.write(
                            f"{time.strftime('%Y-%m-%d %H:%M:%S')} Run failed ({run_label}): {exc}\n"
                        )
                        error_log.write(traceback.format_exc())
                        error_log.write("\n")
                    failed_runs.append(run_label)
                run_bar.update(1)

    run_bar.close()

    if failed_runs:
        print(f"\n{len(failed_runs)} run(s) failed and were skipped:")
        for label in failed_runs:
            print(f"  - {label}")

    if not results:
        print("\nNo successful runs. Skipping summary and plots.")
    else:
        per_run_df, summary_df = summarise_results(results)
        per_run_df.to_csv(output_dir / "per_run_metrics.csv", index=False)
        summary_df.to_csv(output_dir / "summary_metrics.csv", index=False)
        summary_df.sort_values(["dataset", "f1_score"], ascending=[True, False]).to_csv(
            output_dir / "summary_metrics_grouped.csv",
            index=False,
        )

        for metric in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
            save_metric_plot(summary_df, metric, output_dir)
        save_training_time_plot(summary_df, output_dir)
        save_heatmap(summary_df, "accuracy", output_dir)
        save_heatmap(summary_df, "f1_score", output_dir)
        if all("y_true" in result and "avg_probabilities" in result for result in results):
            save_best_model_artifacts(results, summary_df, output_dir)
        else:
            print("Skipping aggregate best-model plots for resumed runs without raw predictions.")

        print(f"\nCompleted {len(results)}/{total_runs} runs successfully.")
        print(f"Results saved to: {output_dir}")

    total_time = time.perf_counter() - overall_start
    config_payload = asdict(config)
    config_payload["output_dir"] = str(config.output_dir)
    config_payload["data_dir"] = str(config.data_dir)
    config_payload["dataset_config"] = (
        str(config.dataset_config) if config.dataset_config is not None else None
    )
    config_payload["total_time"] = total_time
    (output_dir / "run_config.json").write_text(
        json.dumps(config_payload, indent=2),
        encoding="utf-8",
    )
