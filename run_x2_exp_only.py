"""Run experiments for the x2_exp activation function only (all datasets)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tabm_project.data import SELECTED_DATASETS
from tabm_project.experiment import ExperimentConfig, run_experiments


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TabM experiments for the x2_exp activation on all datasets."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(SELECTED_DATASETS),
        choices=sorted(SELECTED_DATASETS),
        help="Datasets to run (default: all).",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--grad-tol", type=float, default=1e-4)
    parser.add_argument("--grad-patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--n-blocks", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--dataset-config", type=Path, default=None)
    parser.add_argument("--wine-quality-threshold", type=int, default=6)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        datasets=args.datasets,
        activations=["x2_exp"],
        seeds=args.seeds,
        data_dir=args.data_dir,
        dataset_config=args.dataset_config,
        wine_quality_threshold=args.wine_quality_threshold,
        epochs=args.epochs,
        patience=args.patience,
        grad_tol=args.grad_tol,
        grad_patience=args.grad_patience,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        hidden_dim=args.hidden_dim,
        n_blocks=args.n_blocks,
        dropout=args.dropout,
        k=args.k,
        device=args.device,
        output_dir=args.output_dir,
    )
    run_experiments(config)


if __name__ == "__main__":
    main()
