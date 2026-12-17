"""Stage 7: Decision Threshold Optimization on Validation Probabilities."""

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.evaluation import compute_classification_metrics

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"


def evaluate_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray,
    model_name: str,
) -> pd.DataFrame:
    """Evaluate classification metrics across candidate probability thresholds."""
    rows: List[Dict] = []
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        metrics = compute_classification_metrics(y_true, y_pred, y_prob)
        rows.append(
            {
                "Model": model_name,
                "Threshold": round(float(thr), 4),
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def select_optimal_threshold(
    sweep_df: pd.DataFrame,
    min_precision: float = 0.85,
) -> pd.Series:
    """Select threshold maximizing F1-score subject to a minimum Precision constraint."""
    feasible = sweep_df[sweep_df["Precision"] >= min_precision]
    if feasible.empty:
        feasible = sweep_df
    # Break F1 ties by higher Recall, then threshold closer to 0.50
    feasible = feasible.assign(dist_half=(feasible["Threshold"] - 0.50).abs())
    best = feasible.sort_values(
        by=["F1", "Recall", "dist_half"],
        ascending=[False, False, True],
    ).iloc[0]
    return best


def generate_stage7_figures(
    all_sweeps: pd.DataFrame,
    optimal_summary: pd.DataFrame,
    fig_dir: Path = FIG_DIR,
) -> None:
    """Generate threshold vs Precision/Recall/F1 and FP/FN trade-off charts."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    focus_models = [
        "XGBoost | Original",
        "XGBoost | Class Weight",
        "Random Forest | Class Weight",
        "Random Forest | SMOTE",
    ]

    # 1. Precision, Recall, F1 vs Threshold (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
    for ax, model_name in zip(axes.flat, focus_models):
        sub = all_sweeps[all_sweeps["Model"] == model_name]
        opt_row = optimal_summary[optimal_summary["Model"] == model_name].iloc[0]
        opt_thr = opt_row["Threshold"]

        ax.plot(sub["Threshold"], sub["Precision"], label="Precision", color="#2b6cb0", linewidth=2)
        ax.plot(sub["Threshold"], sub["Recall"], label="Recall", color="#c53030", linewidth=2)
        ax.plot(sub["Threshold"], sub["F1"], label="F1-score", color="#2f855a", linewidth=2.2)
        ax.axvline(0.50, color="gray", linestyle=":", linewidth=1.3, label="Default (0.50)")
        ax.axvline(opt_thr, color="black", linestyle="--", linewidth=1.5, label=f"Selected ({opt_thr:.2f})")
        ax.set_title(f"{model_name}\nBest F1={opt_row['F1']:.4f} @ thr={opt_thr:.2f}")
        ax.set_xlabel("Classification Threshold")
        ax.set_ylabel("Score")
        ax.set_ylim(0.0, 1.05)
        ax.legend(fontsize=8, loc="lower left")

    plt.tight_layout()
    plt.savefig(fig_dir / "11_stage7_threshold_curves.png", dpi=150)
    plt.close(fig)

    # 2. False Positives vs False Negatives across thresholds for XGBoost variants
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    xgb_models = ["XGBoost | Original", "XGBoost | Class Weight"]
    for ax, model_name in zip(axes, xgb_models):
        sub = all_sweeps[all_sweeps["Model"] == model_name]
        opt_thr = optimal_summary.loc[optimal_summary["Model"] == model_name, "Threshold"].iloc[0]
        ax.plot(sub["Threshold"], sub["FP"], label="False Positives (FP)", color="#2b6cb0", linewidth=2)
        ax.plot(sub["Threshold"], sub["FN"], label="False Negatives (FN)", color="#c53030", linewidth=2)
        ax.axvline(0.50, color="gray", linestyle=":", linewidth=1.3, label="Default (0.50)")
        ax.axvline(opt_thr, color="black", linestyle="--", linewidth=1.5, label=f"Selected ({opt_thr:.2f})")
        ax.set_title(f"FP vs. FN Trade-off: {model_name}")
        ax.set_xlabel("Classification Threshold")
        ax.set_ylabel("Error Count (Validation, N=56,745)")
        ax.set_ylim(0, max(60, int(sub["FP"].quantile(0.90))))
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(fig_dir / "12_stage7_fp_fn_tradeoff.png", dpi=150)
    plt.close(fig)


def run_stage7_threshold_optimization() -> pd.DataFrame:
    """Analyze thresholds on Validation predictions and report optimal cutoffs."""
    npz = np.load(REPORTS_DIR / "stage6_val_probs.npz")
    y_val = npz["y_val"]
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)

    model_names = [k for k in npz.files if k != "y_val"]
    sweep_frames = []
    optimal_rows = []

    for model_name in model_names:
        sweep_df = evaluate_thresholds(y_val, npz[model_name], thresholds, model_name)
        sweep_frames.append(sweep_df)

        default_row = sweep_df[sweep_df["Threshold"] == 0.50].iloc[0]
        best_f1_row = select_optimal_threshold(sweep_df, min_precision=0.85)
        best_unconstrained = select_optimal_threshold(sweep_df, min_precision=0.0)

        optimal_rows.append(
            {
                "Model": model_name,
                "Default_Prec": default_row["Precision"],
                "Default_Rec": default_row["Recall"],
                "Default_F1": default_row["F1"],
                "Default_FP": int(default_row["FP"]),
                "Default_FN": int(default_row["FN"]),
                "Threshold": best_f1_row["Threshold"],
                "Precision": best_f1_row["Precision"],
                "Recall": best_f1_row["Recall"],
                "F1": best_f1_row["F1"],
                "FP": int(best_f1_row["FP"]),
                "FN": int(best_f1_row["FN"]),
                "TP": int(best_f1_row["TP"]),
                "Unconstrained_Best_Thr": best_unconstrained["Threshold"],
                "Unconstrained_Best_F1": best_unconstrained["F1"],
            }
        )

    all_sweeps = pd.concat(sweep_frames, ignore_index=True)
    optimal_df = pd.DataFrame(optimal_rows)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    all_sweeps.to_csv(REPORTS_DIR / "stage7_threshold_sweep.csv", index=False)
    optimal_df.to_csv(REPORTS_DIR / "stage7_optimal_thresholds.csv", index=False)

    print("=" * 85)
    print("STAGE 7: OPTIMAL THRESHOLD SUMMARY ON VALIDATION SET (Objective: Max F1, Prec >= 0.85)")
    print("=" * 85)
    cols = [
        "Model",
        "Default_F1",
        "Default_FP",
        "Default_FN",
        "Threshold",
        "Precision",
        "Recall",
        "F1",
        "TP",
        "FP",
        "FN",
    ]
    print(optimal_df[cols].round(4).to_string(index=False))

    # Print sample decile thresholds for top model (XGBoost | Original)
    xgb_sub = all_sweeps[
        (all_sweeps["Model"] == "XGBoost | Original")
        & (all_sweeps["Threshold"].isin([0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]))
    ]
    print("\n" + "=" * 85)
    print("XGBoost | Original — THRESHOLD GRID (0.10 to 0.90)")
    print("=" * 85)
    print(xgb_sub[["Threshold", "Precision", "Recall", "F1", "TP", "FP", "FN"]].round(4).to_string(index=False))

    generate_stage7_figures(all_sweeps, optimal_df)
    print(f"\nSaved Stage 7 figures to: {FIG_DIR}")
    return optimal_df


if __name__ == "__main__":
    run_stage7_threshold_optimization()
