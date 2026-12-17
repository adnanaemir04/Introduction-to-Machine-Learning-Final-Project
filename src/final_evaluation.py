"""Stage 8: Final Model Selection, Untouched Test Evaluation, and Model Persistence."""

from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

from src.evaluation import compute_classification_metrics
from src.preprocessing import FEATURE_COLUMNS, load_and_clean_data, split_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

SELECTED_MODEL_KEY = "XGBoost | Original"
SELECTED_THRESHOLD = 0.50


def generate_stage8_figure(
    y_test: np.ndarray,
    y_prob: np.ndarray,
    metrics: Dict[str, Any],
    fig_dir: Path = FIG_DIR,
) -> None:
    """Plot Final Test Confusion Matrix, ROC curve, and Precision-Recall curve."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # 1. Confusion Matrix
    cm = np.array([[metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]])
    sns.heatmap(
        cm,
        annot=True,
        fmt=",d",
        cmap="Blues",
        cbar=False,
        ax=axes[0],
        xticklabels=["Pred Legit (0)", "Pred Fraud (1)"],
        yticklabels=["True Legit (0)", "True Fraud (1)"],
        annot_kws={"size": 11},
    )
    axes[0].set_title(
        f"Untouched Test Confusion Matrix\n(N={len(y_test):,}, Thr={SELECTED_THRESHOLD:.2f})"
    )

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[1].plot(fpr, tpr, color="#2b6cb0", linewidth=2.2, label=f"ROC-AUC = {metrics['ROC_AUC']:.4f}")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[1].set_title("Test ROC Curve — Final XGBoost Model")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].legend(loc="lower right")

    # 3. Precision-Recall Curve
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    axes[2].plot(rec, prec, color="#c53030", linewidth=2.2, label=f"PR-AUC = {metrics['PR_AUC']:.4f}")
    axes[2].scatter(
        [metrics["Recall"]],
        [metrics["Precision"]],
        color="black",
        s=70,
        zorder=5,
        label=f"Thr={SELECTED_THRESHOLD:.2f} (P={metrics['Precision']:.3f}, R={metrics['Recall']:.3f})",
    )
    axes[2].set_title("Test Precision-Recall Curve — Final XGBoost Model")
    axes[2].set_xlabel("Recall")
    axes[2].set_ylabel("Precision")
    axes[2].legend(loc="lower left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(fig_dir / "13_stage8_final_test_evaluation.png", dpi=150)
    plt.close(fig)


def run_stage8_final_evaluation() -> Dict[str, Any]:
    """Evaluate the final selected model ONCE on the untouched test set and save artifacts."""
    tuned_pipelines = joblib.load(MODELS_DIR / "stage6_tuned_pipelines.joblib")
    final_pipeline = tuned_pipelines[SELECTED_MODEL_KEY]

    df, _ = load_and_clean_data(drop_duplicates=True)
    splits = split_data(df)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]

    # Evaluate once on untouched Test set
    y_prob_test = final_pipeline.predict_proba(X_test)[:, 1]
    y_pred_test = (y_prob_test >= SELECTED_THRESHOLD).astype(int)
    test_metrics = compute_classification_metrics(y_test, y_pred_test, y_prob_test)

    # Load corresponding Validation metrics from Stage 6 for side-by-side reporting
    stage6_df = pd.read_csv(REPORTS_DIR / "stage6_tuned_models.csv")
    val_row = stage6_df[
        (stage6_df["Algorithm"] == "XGBoost") & (stage6_df["Strategy"] == "Original")
    ].iloc[0]
    val_metrics = {
        "Accuracy": float(val_row["Accuracy"]),
        "Precision": float(val_row["Precision"]),
        "Recall": float(val_row["Recall"]),
        "F1": float(val_row["F1"]),
        "ROC_AUC": float(val_row["ROC_AUC"]),
        "PR_AUC": float(val_row["PR_AUC"]),
        "TN": int(val_row["TN"]),
        "FP": int(val_row["FP"]),
        "FN": int(val_row["FN"]),
        "TP": int(val_row["TP"]),
    }

    comparison_df = pd.DataFrame(
        [
            {"Split": "Validation (N=56,745)", "Threshold": SELECTED_THRESHOLD, **val_metrics},
            {"Split": "Untouched Test (N=56,746)", "Threshold": SELECTED_THRESHOLD, **test_metrics},
        ]
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(REPORTS_DIR / "stage8_final_test_metrics.csv", index=False)

    generate_stage8_figure(y_test.to_numpy(), y_prob_test, test_metrics)

    # Prepare clean sample records from Validation (never from Test) and Train medians for app UI
    y_prob_val = final_pipeline.predict_proba(X_val)[:, 1]
    val_legit_idx = y_val[(y_val == 0) & (y_prob_val < SELECTED_THRESHOLD)].index[0]
    val_fraud_idx = y_val[(y_val == 1) & (y_prob_val >= SELECTED_THRESHOLD)].index[0]
    sample_transactions = {
        "Legitimate Sample (Validation)": {
            col: float(X_val.loc[val_legit_idx, col]) for col in FEATURE_COLUMNS
        },
        "Fraudulent Sample (Validation)": {
            col: float(X_val.loc[val_fraud_idx, col]) for col in FEATURE_COLUMNS
        },
    }
    feature_medians = {col: float(X_train[col].median()) for col in FEATURE_COLUMNS}

    bundle = {
        "pipeline": final_pipeline,
        "model_name": f"{SELECTED_MODEL_KEY} (Tuned)",
        "threshold": SELECTED_THRESHOLD,
        "feature_columns": FEATURE_COLUMNS,
        "best_params": final_pipeline.named_steps["classifier"].get_params(),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "feature_medians": feature_medians,
        "sample_transactions": sample_transactions,
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "final_fraud_model.joblib"
    joblib.dump(bundle, model_path)

    print("=" * 80)
    print(f"STAGE 8: FINAL MODEL EVALUATION — {SELECTED_MODEL_KEY} (Threshold={SELECTED_THRESHOLD:.2f})")
    print("=" * 80)
    print(comparison_df.round(4).to_string(index=False))
    print(f"\nSaved final model bundle to: {model_path}")
    print(f"Saved Stage 8 figure to: {FIG_DIR / '13_stage8_final_test_evaluation.png'}")
    return bundle


if __name__ == "__main__":
    run_stage8_final_evaluation()
