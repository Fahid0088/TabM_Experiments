from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import RocCurveDisplay
from sklearn.preprocessing import label_binarize


def save_metric_plot(summary_df: pd.DataFrame, metric: str, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for dataset_name, subset in summary_df.groupby("dataset"):
        ordered = subset.sort_values("activation")
        ax.plot(
            ordered["activation"],
            ordered[metric],
            marker="o",
            label=dataset_name,
        )
    ax.set_title(f"Activation Function vs {metric.replace('_', ' ').title()}")
    ax.set_xlabel("Activation Function")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"{metric}_comparison.png", dpi=200)
    plt.close(fig)


def save_training_time_plot(summary_df: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    pivot = summary_df.pivot(index="dataset", columns="activation", values="training_time")
    x = np.arange(len(pivot.index))
    width = 0.12
    for idx, activation in enumerate(pivot.columns):
        ax.bar(x + idx * width, pivot[activation], width=width, label=activation)
    ax.set_xticks(x + width * (len(pivot.columns) - 1) / 2)
    ax.set_xticklabels(pivot.index, rotation=10)
    ax.set_ylabel("Training Time (s)")
    ax.set_title("Training Time by Dataset and Activation")
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(output_dir / "training_time_comparison.png", dpi=200)
    plt.close(fig)


def save_heatmap(summary_df: pd.DataFrame, metric: str, output_dir: Path) -> None:
    pivot = summary_df.pivot(index="dataset", columns="activation", values=metric)
    fig, ax = plt.subplots(figsize=(10, 4))
    image = ax.imshow(pivot.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_title(f"{metric.replace('_', ' ').title()} Heatmap")
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.iloc[i, j]:.3f}", ha="center", va="center", color="white")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / f"{metric}_heatmap.png", dpi=200)
    plt.close(fig)


def save_confusion_matrix_plot(
    confusion_matrix: np.ndarray,
    class_names: list[str],
    title: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(confusion_matrix, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(class_names)
    for i in range(confusion_matrix.shape[0]):
        for j in range(confusion_matrix.shape[1]):
            ax.text(j, i, int(confusion_matrix[i, j]), ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_roc_plot(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
    title: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    if probabilities.shape[1] == 2:
        RocCurveDisplay.from_predictions(y_true, probabilities[:, 1], ax=ax)
    else:
        y_binarized = label_binarize(y_true, classes=list(range(probabilities.shape[1])))
        for class_index, class_name in enumerate(class_names):
            RocCurveDisplay.from_predictions(
                y_binarized[:, class_index],
                probabilities[:, class_index],
                name=f"class={class_name}",
                ax=ax,
            )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
