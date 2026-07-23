from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml, load_breast_cancer, load_iris
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    display_name: str
    task_type: str
    loader: Callable[
        [Path, Mapping[str, Mapping[str, object]] | None, int], tuple[pd.DataFrame, pd.Series]
    ]


@dataclass(frozen=True)
class FileDatasetSpec:
    path_candidates: tuple[str, ...]
    target_candidates: tuple[str, ...]
    drop_columns: tuple[str, ...] = ()
    sep: str | None = ","
    file_type: str = "auto"
    encoding: str | None = None
    header: int = 0


@dataclass(frozen=True)
class PreparedDataset:
    name: str
    display_name: str
    task_type: str
    n_classes: int
    class_names: list[str]
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    input_dim: int


def _resolve_column(columns: pd.Index, candidates: tuple[str, ...]) -> str:
    for candidate in candidates:
        if candidate in columns:
            return candidate
    lower_map = {col.lower(): col for col in columns}
    for candidate in candidates:
        match = lower_map.get(candidate.lower())
        if match is not None:
            return match
    raise KeyError(f"Target column not found. Tried: {candidates}")


def _resolve_file_path(
    data_dir: Path,
    candidates: tuple[str, ...],
    override: Mapping[str, object] | None,
) -> Path:
    if override and "path" in override:
        candidate_path = Path(str(override["path"]))
        return candidate_path if candidate_path.is_absolute() else data_dir / candidate_path
    for relative in candidates:
        candidate_path = data_dir / relative
        if candidate_path.exists():
            return candidate_path
    readable = ", ".join(str(data_dir / path) for path in candidates)
    raise FileNotFoundError(
        "Dataset file not found. Provide --data-dir with expected files or use "
        f"--dataset-config to override paths. Expected one of: {readable}"
    )


def _load_file_dataset(
    dataset_name: str,
    spec: FileDatasetSpec,
    data_dir: Path,
    overrides: Mapping[str, Mapping[str, object]] | None,
) -> tuple[pd.DataFrame, pd.Series]:
    override = overrides.get(dataset_name) if overrides else None
    file_path = _resolve_file_path(data_dir, spec.path_candidates, override)
    file_type = (
        str(override.get("file_type"))
        if override and override.get("file_type") is not None
        else spec.file_type
    )
    if file_type == "auto":
        file_type = "excel" if file_path.suffix.lower() in {".xls", ".xlsx"} else "csv"
    if file_type == "excel":
        df = pd.read_excel(file_path, header=spec.header)
    else:
        sep = override.get("sep", spec.sep) if override else spec.sep
        encoding = override.get("encoding", spec.encoding) if override else spec.encoding
        df = pd.read_csv(file_path, sep=sep, encoding=encoding, engine="python")
    target_candidates = spec.target_candidates
    if override and "target" in override:
        target_candidates = (str(override["target"]),)
    target_col = _resolve_column(df.columns, target_candidates)
    drop_columns = set(spec.drop_columns)
    if override and "drop_columns" in override and override["drop_columns"] is not None:
        drop_columns.update(list(override["drop_columns"]))
    drop_columns = [col for col in drop_columns if col in df.columns]
    x_df = df.drop(columns=[target_col, *drop_columns])
    y = df[target_col]
    return x_df, y


def _load_adult_income(
    _data_dir: Path,
    overrides: Mapping[str, Mapping[str, object]] | None,
    _wine_quality_threshold: int,
) -> tuple[pd.DataFrame, pd.Series]:
    spec = FileDatasetSpec(path_candidates=("adult_income\\data.csv",), target_candidates=("target",))
    if (overrides and "adult_income" in overrides and "path" in overrides["adult_income"]) or (
        _data_dir / "adult_income" / "data.csv"
    ).exists():
        return _load_file_dataset("adult_income", spec, _data_dir, overrides)
    dataset = fetch_openml(name="adult", version=2, as_frame=True, parser="auto")
    x = dataset.data.copy()
    y = pd.Series(dataset.target, name="target").copy()
    return x, y


def _load_bank_marketing(
    _data_dir: Path,
    overrides: Mapping[str, Mapping[str, object]] | None,
    _wine_quality_threshold: int,
) -> tuple[pd.DataFrame, pd.Series]:
    spec = FileDatasetSpec(
        path_candidates=("bank_marketing\\bank.csv",),
        target_candidates=("y", "target"),
        sep=";",
    )
    if (
        overrides and "bank_marketing" in overrides and "path" in overrides["bank_marketing"]
    ) or (_data_dir / "bank_marketing" / "bank.csv").exists():
        return _load_file_dataset("bank_marketing", spec, _data_dir, overrides)
    dataset = fetch_openml(
        name="bank-marketing", version=1, as_frame=True, parser="auto"
    )
    x = dataset.data.copy()
    y = pd.Series(dataset.target, name="target").copy()
    return x, y


def _load_iris(
    _data_dir: Path,
    _overrides: Mapping[str, Mapping[str, object]] | None,
    _wine_quality_threshold: int,
) -> tuple[pd.DataFrame, pd.Series]:
    dataset = load_iris(as_frame=True)
    x = dataset.data.copy()
    y = dataset.target.map(lambda idx: dataset.target_names[idx]).rename("target")
    return x, y


def _load_breast_cancer(
    _data_dir: Path,
    _overrides: Mapping[str, Mapping[str, object]] | None,
    _wine_quality_threshold: int,
) -> tuple[pd.DataFrame, pd.Series]:
    dataset = load_breast_cancer(as_frame=True)
    x = dataset.data.copy()
    y = dataset.target.map(lambda idx: dataset.target_names[idx]).rename("target")
    return x, y


def _load_otto(
    data_dir: Path,
    overrides: Mapping[str, Mapping[str, object]] | None,
    _wine_quality_threshold: int,
) -> tuple[pd.DataFrame, pd.Series]:
    spec = FileDatasetSpec(
        path_candidates=("otto_group\\train.csv", "otto\\train.csv"),
        target_candidates=("target",),
        drop_columns=("id",),
    )
    try:
        return _load_file_dataset("otto_group", spec, data_dir, overrides)
    except FileNotFoundError:
        print("  -> Local file not found, fetching Otto Group from OpenML (id=41164)...")
        dataset = fetch_openml(data_id=41164, as_frame=True, parser="auto")
        x = dataset.data.copy()
        y = pd.Series(dataset.target, name="target").copy()
        return x, y


def _load_home_credit(
    data_dir: Path,
    overrides: Mapping[str, Mapping[str, object]] | None,
    _wine_quality_threshold: int,
) -> tuple[pd.DataFrame, pd.Series]:
    spec = FileDatasetSpec(
        path_candidates=(
            "home_credit\\application_train.csv",
            "home_credit_default_risk\\application_train.csv",
        ),
        target_candidates=("TARGET", "target"),
        drop_columns=("SK_ID_CURR",),
    )
    try:
        return _load_file_dataset("home_credit", spec, data_dir, overrides)
    except FileNotFoundError:
        print("  -> Local file not found, fetching Home Credit from OpenML (id=42477)...")
        dataset = fetch_openml(data_id=42477, as_frame=True, parser="auto")
        x = dataset.data.copy()
        y = pd.Series(dataset.target, name="target").copy()
        return x, y


def _load_santander(
    data_dir: Path,
    overrides: Mapping[str, Mapping[str, object]] | None,
    _wine_quality_threshold: int,
) -> tuple[pd.DataFrame, pd.Series]:
    spec = FileDatasetSpec(
        path_candidates=(
            "santander_customer\\train.csv",
            "santander\\train.csv",
        ),
        target_candidates=("target", "TARGET"),
        drop_columns=("ID_code",),
    )
    try:
        return _load_file_dataset("santander_customer", spec, data_dir, overrides)
    except FileNotFoundError:
        print("  -> Local file not found, fetching Santander from OpenML (id=42175)...")
        dataset = fetch_openml(data_id=42175, as_frame=True, parser="auto")
        x = dataset.data.copy()
        y = pd.Series(dataset.target, name="target").copy()
        return x, y


def _load_give_me_some_credit(
    data_dir: Path,
    overrides: Mapping[str, Mapping[str, object]] | None,
    _wine_quality_threshold: int,
) -> tuple[pd.DataFrame, pd.Series]:
    spec = FileDatasetSpec(
        path_candidates=(
            "give_me_some_credit\\cs-training.csv",
            "give_me_some_credit\\cs-training.csv.zip",
        ),
        target_candidates=("SeriousDlqin2yrs",),
        drop_columns=("Unnamed: 0", "ID"),
    )
    try:
        return _load_file_dataset("give_me_some_credit", spec, data_dir, overrides)
    except FileNotFoundError:
        print("  -> Local file not found, fetching Give Me Some Credit from OpenML (id=42178)...")
        dataset = fetch_openml(data_id=42178, as_frame=True, parser="auto")
        x = dataset.data.copy()
        y = pd.Series(dataset.target, name="target").copy()
        return x, y


def _load_credit_card_default(
    data_dir: Path,
    overrides: Mapping[str, Mapping[str, object]] | None,
    _wine_quality_threshold: int,
) -> tuple[pd.DataFrame, pd.Series]:
    spec = FileDatasetSpec(
        path_candidates=(
            "credit_card_default\\default of credit card clients.xls",
            "credit_card_default\\default of credit card clients.xlsx",
            "credit_card_default\\default_of_credit_card_clients.xls",
            "credit_card_default\\default_of_credit_card_clients.xlsx",
            "credit_card_default\\UCI_Credit_Card.csv",
        ),
        target_candidates=(
            "default payment next month",
            "default.payment.next.month",
            "default_payment_next_month",
            "DEFAULT",
            "default",
        ),
        drop_columns=("ID",),
        header=1,
    )
    return _load_file_dataset("credit_card_default", spec, data_dir, overrides)


def _load_wine_quality(
    data_dir: Path,
    overrides: Mapping[str, Mapping[str, object]] | None,
    wine_quality_threshold: int,
) -> tuple[pd.DataFrame, pd.Series]:
    spec = FileDatasetSpec(
        path_candidates=(
            "wine_quality\\WineQT.csv",
            "wine_quality\\winequality-red.csv",
            "wine_quality\\winequality-white.csv",
            "wine_quality\\winequality.csv",
        ),
        target_candidates=("quality",),
        drop_columns=("Id", "id"),
        sep=None,
    )
    x_df, y = _load_file_dataset("wine_quality", spec, data_dir, overrides)
    y = (y.astype(float) >= float(wine_quality_threshold)).astype(int)
    return x_df, y


DATASET_SPECS = {
    "otto_group": DatasetSpec(
        name="otto_group",
        display_name="Otto Group Product Classification",
        task_type="multiclass",
        loader=_load_otto,
    ),
    "home_credit": DatasetSpec(
        name="home_credit",
        display_name="Home Credit Default Risk",
        task_type="binary",
        loader=_load_home_credit,
    ),
    "santander_customer": DatasetSpec(
        name="santander_customer",
        display_name="Santander Customer Transaction",
        task_type="binary",
        loader=_load_santander,
    ),
    "give_me_some_credit": DatasetSpec(
        name="give_me_some_credit",
        display_name="Give Me Some Credit",
        task_type="binary",
        loader=_load_give_me_some_credit,
    ),
    "credit_card_default": DatasetSpec(
        name="credit_card_default",
        display_name="Credit Card Default",
        task_type="binary",
        loader=_load_credit_card_default,
    ),
    "bank_marketing": DatasetSpec(
        name="bank_marketing",
        display_name="Bank Marketing",
        task_type="binary",
        loader=_load_bank_marketing,
    ),
    "adult_income": DatasetSpec(
        name="adult_income",
        display_name="Adult Income",
        task_type="binary",
        loader=_load_adult_income,
    ),
    "iris": DatasetSpec(
        name="iris",
        display_name="Iris",
        task_type="multiclass",
        loader=_load_iris,
    ),
    "wine_quality": DatasetSpec(
        name="wine_quality",
        display_name="Wine Quality",
        task_type="binary",
        loader=_load_wine_quality,
    ),
    "breast_cancer_wisconsin": DatasetSpec(
        name="breast_cancer_wisconsin",
        display_name="Breast Cancer Wisconsin",
        task_type="binary",
        loader=_load_breast_cancer,
    ),
}

SELECTED_DATASETS = tuple(DATASET_SPECS)


def load_and_prepare_dataset(
    dataset_name: str,
    seed: int,
    data_dir: Path,
    dataset_overrides: Mapping[str, Mapping[str, object]] | None,
    wine_quality_threshold: int,
    val_size: float = 0.15,
    test_size: float = 0.15,
) -> PreparedDataset:
    spec = DATASET_SPECS[dataset_name]
    x_df, y_raw = spec.loader(data_dir, dataset_overrides, wine_quality_threshold)

    categorical_columns = list(
        x_df.select_dtypes(include=["object", "category", "bool"]).columns
    )
    numeric_columns = [col for col in x_df.columns if col not in categorical_columns]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_columns),
            ("cat", categorical_transformer, categorical_columns),
        ]
    )

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw.astype(str))

    x_trainval, x_test, y_trainval, y_test = train_test_split(
        x_df,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )
    adjusted_val_size = val_size / (1.0 - test_size)
    x_train, x_val, y_train, y_val = train_test_split(
        x_trainval,
        y_trainval,
        test_size=adjusted_val_size,
        random_state=seed,
        stratify=y_trainval,
    )

    x_train_np = preprocessor.fit_transform(x_train).astype(np.float32)
    x_val_np = preprocessor.transform(x_val).astype(np.float32)
    x_test_np = preprocessor.transform(x_test).astype(np.float32)

    class_names = list(label_encoder.classes_)

    return PreparedDataset(
        name=spec.name,
        display_name=spec.display_name,
        task_type=spec.task_type,
        n_classes=len(class_names),
        class_names=class_names,
        x_train=x_train_np,
        y_train=y_train.astype(np.int64),
        x_val=x_val_np,
        y_val=y_val.astype(np.int64),
        x_test=x_test_np,
        y_test=y_test.astype(np.int64),
        input_dim=x_train_np.shape[1],
    )
