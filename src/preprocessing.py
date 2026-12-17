"""Stage 3: Data Preprocessing & Leakage-Free Pipeline Utilities."""

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"

RANDOM_STATE = 42
PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
SCALED_COLUMNS = ["Time", "Amount"]
FEATURE_COLUMNS = ["Time"] + PCA_COLUMNS + ["Amount"]
TARGET_COLUMN = "Class"


def load_and_clean_data(
    data_path: Path = DATA_PATH,
    drop_duplicates: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load dataset, check missing values, and optionally remove exact duplicates."""
    df = pd.read_csv(data_path)
    raw_rows = len(df)
    missing_count = int(df.isnull().sum().sum())
    if missing_count > 0:
        df = df.dropna().reset_index(drop=True)

    duplicate_count = int(df.duplicated(keep="first").sum())
    dup_by_class = (
        df.loc[df.duplicated(keep="first"), TARGET_COLUMN]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    if drop_duplicates:
        df = df.drop_duplicates(keep="first").reset_index(drop=True)

    summary = {
        "raw_rows": raw_rows,
        "missing_values": missing_count,
        "duplicates_found": duplicate_count,
        "duplicates_by_class": dup_by_class,
        "clean_rows": len(df),
        "clean_class_counts": df[TARGET_COLUMN].value_counts().sort_index().to_dict(),
    }
    return df, summary


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.20,
    val_size_of_trainval: float = 0.25,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """Perform stratified 60/20/20 train/validation/test split preserving class proportions."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_size_of_trainval,
        stratify=y_train_val,
        random_state=random_state,
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "X_train_val": X_train_val,
        "y_train_val": y_train_val,
    }


def build_preprocessor(scaler_type: str = "robust") -> ColumnTransformer:
    """Create a ColumnTransformer scaling Time and Amount while passing V1-V28 through."""
    if scaler_type == "robust":
        scaler = RobustScaler()
    elif scaler_type == "standard":
        scaler = StandardScaler()
    else:
        raise ValueError(f"Unsupported scaler_type: {scaler_type}")

    return ColumnTransformer(
        transformers=[
            ("scale_time_amount", scaler, SCALED_COLUMNS),
            ("pca_features", "passthrough", PCA_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def compute_scale_pos_weight(y: pd.Series) -> float:
    """Compute negative-to-positive ratio strictly from training labels for XGBoost."""
    n_neg = int((y == 0).sum())
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        raise ValueError("Positive class count cannot be zero.")
    return n_neg / n_pos


def build_model_pipeline(
    estimator: Any,
    imbalance_strategy: str = "original",
    scaler_type: str = "robust",
    random_state: int = RANDOM_STATE,
) -> ImbPipeline:
    """Build a leakage-free pipeline for Original, Class Weight, or SMOTE experiments."""
    steps = [("preprocessor", build_preprocessor(scaler_type=scaler_type))]
    if imbalance_strategy == "smote":
        steps.append(("smote", SMOTE(random_state=random_state)))
    elif imbalance_strategy not in ("original", "class_weight"):
        raise ValueError(f"Unsupported imbalance_strategy: {imbalance_strategy}")

    steps.append(("classifier", estimator))
    return ImbPipeline(steps=steps)


def run_stage3_verification() -> None:
    """Verify cleaning, stratified splits, scaling comparison, and SMOTE behavior."""
    df, summary = load_and_clean_data(drop_duplicates=True)
    print("=" * 70)
    print("1. CLEANING & DEDUPLICATION SUMMARY")
    print("=" * 70)
    for k, v in summary.items():
        print(f"  {k}: {v}")

    splits = split_data(df)
    print("\n" + "=" * 70)
    print("2. STRATIFIED SPLIT SUMMARY (60% Train / 20% Val / 20% Test)")
    print("=" * 70)
    for name in ["train", "val", "test"]:
        X_part = splits[f"X_{name}"]
        y_part = splits[f"y_{name}"]
        n_total = len(y_part)
        n_fraud = int((y_part == 1).sum())
        n_legit = int((y_part == 0).sum())
        print(
            f"  {name.upper():>5s}: {n_total:>7,} rows | "
            f"Legit={n_legit:>7,} | Fraud={n_fraud:>3d} ({n_fraud / n_total * 100:.4f}%)"
        )

    # Verify zero index overlap and zero exact-row overlap across splits
    idx_train = set(splits["X_train"].index)
    idx_val = set(splits["X_val"].index)
    idx_test = set(splits["X_test"].index)
    assert idx_train.isdisjoint(idx_val)
    assert idx_train.isdisjoint(idx_test)
    assert idx_val.isdisjoint(idx_test)
    print("  Index overlap across splits: 0 (verified)")

    # Compare RobustScaler vs StandardScaler strictly on X_train
    print("\n" + "=" * 70)
    print("3. SCALER COMPARISON ON TRAINING SET (Time & Amount)")
    print("=" * 70)
    for s_type in ["robust", "standard"]:
        prep = build_preprocessor(scaler_type=s_type)
        X_tr_scaled = prep.fit_transform(splits["X_train"])
        scaled_df = pd.DataFrame(
            X_tr_scaled[:, :2],
            columns=["Time_scaled", "Amount_scaled"],
        )
        print(f"\n  Scaler: {s_type.upper()}")
        print(scaled_df.agg(["mean", "median", "std", "min", "max"]).round(4).to_string())

    # Verify SMOTE only on scaled X_train
    print("\n" + "=" * 70)
    print("4. IMBALANCE STRATEGIES VERIFICATION (Fit on Train Only)")
    print("=" * 70)
    y_train = splits["y_train"]
    spw = compute_scale_pos_weight(y_train)
    print(f"  Class Weighting -> XGBoost scale_pos_weight (Train): {spw:.2f}")

    prep_robust = build_preprocessor("robust")
    X_tr_proc = prep_robust.fit_transform(splits["X_train"])
    smote = SMOTE(random_state=RANDOM_STATE)
    X_tr_res, y_tr_res = smote.fit_resample(X_tr_proc, y_train)
    res_counts = pd.Series(y_tr_res).value_counts().sort_index().to_dict()
    print(f"  SMOTE (Train only) -> Before: {y_train.value_counts().sort_index().to_dict()} | After: {res_counts}")
    print(f"  Validation distribution preserved: {splits['y_val'].value_counts().sort_index().to_dict()}")
    print(f"  Test distribution preserved (untouched): {splits['y_test'].value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    run_stage3_verification()
