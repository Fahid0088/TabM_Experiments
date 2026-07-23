# TabM Activation Function Study

This project implements a TabM-style classifier pipeline for studying how different activation functions affect tabular deep learning performance.

The implementation follows the scope in `project_proposal.pdf`:

- `12` activation functions:
  - `gelu`
  - `swish`
  - `mish`
  - `elu`
  - `relu`
  - `sigmoid`
  - `tanh`
  - `leaky_relu`
  - `tanh_relu`
  - `elish`
  - `selu`
  - `x2_exp` (custom: x^2 for x>0, x/(1-e^-x) for x<=0)
- `10` datasets:
  - `otto_group`
  - `home_credit`
  - `santander_customer`
  - `give_me_some_credit`
  - `credit_card_default`
  - `bank_marketing`
  - `adult_income`
  - `iris`
  - `wine_quality`
  - `breast_cancer_wisconsin`

The code follows the TabM paper at a practical level:

- A shared MLP-style backbone
- BatchEnsemble-style adapters in the backbone
- Independent prediction heads for the implicit submodels
- Ensemble predictions formed by averaging probabilities across submodels

## Project layout

```text
run_experiments.py
requirements.txt
src/tabm_project/
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run all default experiments

```powershell
python run_experiments.py
```

This runs all dataset-activation combinations using the project defaults and writes outputs to `artifacts/`.

## Run a smaller smoke test

```powershell
python run_experiments.py --datasets iris --activations relu --epochs 5 --patience 2 --k 8
```

## Outputs

Each run produces:

- `artifacts/per_run_metrics.csv`
- `artifacts/summary_metrics.csv`
- `artifacts/summary_metrics_grouped.csv`
- `artifacts/metrics/*.json` (per-run metrics + confusion matrix)
- `artifacts/models/*.pt` (per-run model checkpoints)
- comparison charts
- per-run confusion matrices
- per-run ROC plots
- per-experiment prediction files

## Camera-ready experiment results

The curated outputs used for the camera-ready revision are under `New_Experiments_Results/`:

- `tabm_multiseed/metrics/`: saved metric record for every completed TabM run;
- `tabm_multiseed/summary_metrics*.csv` and `per_run_metrics.csv`: consolidated multi-seed metrics;
- `baselines/`: XGBoost and LightGBM comparisons;
- `significance_tests/`: paired comparison output; and
- `tables/`: publication-ready dataset and baseline summary tables.

Large, regenerable checkpoints, raw predictions, per-run plots, logs, archives, local datasets, and virtual environments are deliberately excluded from version control.

## Notes

- Binary and multiclass classification are both supported.
- Dataset splits are stratified for fairness across activation functions.
- Categorical features are one-hot encoded and numeric features are standardized.
- Early stopping is based on validation ROC-AUC and gradient convergence.

## Dataset files

Some datasets (Adult, Bank Marketing, Iris, Breast Cancer) are loaded automatically via OpenML or scikit-learn. Kaggle datasets are expected under `data\` by default:

```text
data\
  otto_group\train.csv
  home_credit\application_train.csv
  santander_customer\train.csv
  give_me_some_credit\cs-training.csv
  credit_card_default\default of credit card clients.xls  (or .xlsx / csv)
  wine_quality\WineQT.csv  (or winequality-red.csv / winequality-white.csv)
```

If your file names or target columns differ, pass a JSON config:

```powershell
python run_experiments.py --dataset-config data\datasets.json
```

Example `datasets.json`:

```json
{
  "credit_card_default": {
    "path": "D:\\datasets\\credit_card\\UCI_Credit_Card.csv",
    "target": "default.payment.next.month",
    "drop_columns": ["ID"]
  }
}
```

For Wine Quality, the target is binarized as `quality >= --wine-quality-threshold` (default: 6).

## Reference material

- Local proposal: `project_proposal.pdf`
- Local paper copy: `TabM.pdf`
- Official TabM repository: <https://github.com/yandex-research/tabm>
- OpenReview paper page: <https://openreview.net/forum?id=Sd4wYYOhmY>
