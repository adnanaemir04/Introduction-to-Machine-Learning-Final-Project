"""Stage 4: Train and evaluate all 9 initial model-experiment combinations."""

import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.evaluation import compute_classification_metrics
from src.preprocessing import (
    RANDOM_STATE,
    build_model_pipeline,
    compute_scale_pos_weight,
    load_and_clean_data,
    split_data,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"


def get_initial_estimator(
    algorithm: str,
    strategy: str,
    scale_pos_weight: float,
) -> Any:
    """Instantiate one of the three selected algorithms for a given strategy."""
    if algorithm == "Logistic Regression":
        cw = "balanced" if strategy == "class_weight" else None
        return LogisticRegression(
            max_iter=1000,
            class_weight=cw,
            random_state=RANDOM_STATE,
        )
    if algorithm == "Random Forest":
        cw = "balanced" if strategy == "class_weight" else None
        return RandomForestClassifier(
            n_estimators=100,
            class_weight=cw,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    if algorithm == "XGBoost":
        spw = scale_pos_weight if strategy == "class_weight" else 1.0
        return XGBClassifier(
            n_estimators=100,
            scale_pos_weight=spw,
            base_score=0.5,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    raise ValueError(f"Unsupported algorithm: {algorithm}")


def run_stage4_experiments() -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Train all 9 (algorithm x imbalance strategy) models on Train and evaluate on Val."""
    df, _ = load_and_clean_data(drop_duplicates=True)
    splits = split_data(df)

    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    spw = compute_scale_pos_weight(y_train)

    algorithms = ["Logistic Regression", "Random Forest", "XGBoost"]
    strategies = [
        ("original", "Original"),
        ("class_weight", "Class Weight"),
        ("smote", "SMOTE"),
    ]

    results: List[Dict[str, Any]] = []
    val_probs: Dict[str, np.ndarray] = {"y_val": y_val.to_numpy()}

    for algo in algorithms:
        for strat_key, strat_label in strategies:
            estimator = get_initial_estimator(algo, strat_key, scale_pos_weight=spw)
            pipeline = build_model_pipeline(
                estimator=estimator,
                imbalance_strategy=strat_key,
                scaler_type="robust",
                random_state=RANDOM_STATE,
            )

            t0 = time.perf_counter()
            pipeline.fit(X_train, y_train)
            fit_time = time.perf_counter() - t0

            y_pred = pipeline.predict(X_val)
            y_prob = pipeline.predict_proba(X_val)[:, 1]
            metrics = compute_classification_metrics(y_val, y_pred, y_prob)

            key = f"{algo} | {strat_label}"
            val_probs[key] = y_prob.astype(np.float32)

            row = {
                "Algorithm": algo,
                "Strategy": strat_label,
                "Fit_Time_Sec": round(fit_time, 2),
                **metrics,
            }
            results.append(row)
            print(
                f"Done: {key:<36s} | "
                f"Prec={metrics['Precision']:.4f} Rec={metrics['Recall']:.4f} "
                f"F1={metrics['F1']:.4f} PR-AUC={metrics['PR_AUC']:.4f} "
                f"ROC-AUC={metrics['ROC_AUC']:.4f} ({fit_time:.2f}s)"
            )

    results_df = pd.DataFrame(results)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(REPORTS_DIR / "stage4_initial_models.csv", index=False)
    np.savez_compressed(REPORTS_DIR / "stage4_val_probs.npz", **val_probs)
    return results_df, val_probs


if __name__ == "__main__":
    df_res, _ = run_stage4_experiments()
    print("\n" + "=" * 80)
    print("STAGE 4 SUMMARY TABLE (EVALUATED ON VALIDATION SET)")
    print("=" * 80)
    cols = ["Algorithm", "Strategy", "Precision", "Recall", "F1", "PR_AUC", "ROC_AUC", "Accuracy", "TP", "FP", "FN", "Fit_Time_Sec"]
    print(df_res[cols].round(4).to_string(index=False))
