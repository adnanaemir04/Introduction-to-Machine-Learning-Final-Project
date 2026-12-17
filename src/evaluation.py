"""Stage 5: Model evaluation metrics, comparison analysis, and visualizations."""

from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, Any]:
    """Compute standard and imbalance-aware classification metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, y_prob)),
        "PR_AUC": float(average_precision_score(y_true, y_prob)),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def compute_dummy_baseline(y_true: np.ndarray) -> Dict[str, Any]:
    """Evaluate a trivial all-legitimate classifier to illustrate the accuracy paradox."""
    y_pred = np.zeros_like(y_true)
    y_prob = np.zeros_like(y_true, dtype=float)
    return compute_classification_metrics(y_true, y_pred, y_prob)


def summarize_imbalance_effects(df_results: pd.DataFrame) -> pd.DataFrame:
    """Compute metric deltas of Class Weight and SMOTE relative to Original per algorithm."""
    rows = []
    for algo, grp in df_results.groupby("Algorithm", sort=False):
        base = grp.loc[grp["Strategy"] == "Original"].iloc[0]
        for _, row in grp.iterrows():
            if row["Strategy"] == "Original":
                continue
            rows.append(
                {
                    "Algorithm": algo,
                    "Strategy": row["Strategy"],
                    "d_Precision": row["Precision"] - base["Precision"],
                    "d_Recall": row["Recall"] - base["Recall"],
                    "d_F1": row["F1"] - base["F1"],
                    "d_PR_AUC": row["PR_AUC"] - base["PR_AUC"],
                    "d_FP": int(row["FP"] - base["FP"]),
                    "d_FN": int(row["FN"] - base["FN"]),
                }
            )
    return pd.DataFrame(rows)


def generate_stage5_figures(
    df_results: pd.DataFrame,
    val_probs: Dict[str, np.ndarray],
    fig_dir: Path = FIG_DIR,
) -> None:
    """Generate comprehensive Stage 5 model comparison visualizations."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    y_val = val_probs["y_val"]

    # 1. Grouped bar comparison of Precision, Recall, F1, PR-AUC
    metrics_to_plot = ["Precision", "Recall", "F1", "PR_AUC"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    palette = {"Original": "#4a5568", "Class Weight": "#2b6cb0", "SMOTE": "#c53030"}

    for ax, metric in zip(axes.flat, metrics_to_plot):
        sns.barplot(
            data=df_results,
            x="Algorithm",
            y=metric,
            hue="Strategy",
            palette=palette,
            ax=ax,
        )
        ax.set_title(f"Validation {metric} by Algorithm & Imbalance Strategy")
        ax.set_ylim(0, 1.08)
        ax.set_xlabel("")
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
        ax.legend(title="Strategy", fontsize=8, title_fontsize=8)

    plt.tight_layout()
    plt.savefig(fig_dir / "06_stage5_metrics_comparison.png", dpi=150)
    plt.close(fig)

    # 2. ROC and Precision-Recall curves for all 9 models
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    algo_colors = {
        "Logistic Regression": "#718096",
        "Random Forest": "#2b6cb0",
        "XGBoost": "#c53030",
    }
    strat_styles = {"Original": "-", "Class Weight": "--", "SMOTE": ":"}

    for _, row in df_results.iterrows():
        key = f"{row['Algorithm']} | {row['Strategy']}"
        y_prob = val_probs[key]
        color = algo_colors[row["Algorithm"]]
        ls = strat_styles[row["Strategy"]]

        fpr, tpr, _ = roc_curve(y_val, y_prob)
        axes[0].plot(
            fpr,
            tpr,
            color=color,
            linestyle=ls,
            linewidth=1.8,
            label=f"{key} ({row['ROC_AUC']:.3f})",
        )

        prec_curve, rec_curve, _ = precision_recall_curve(y_val, y_prob)
        axes[1].plot(
            rec_curve,
            prec_curve,
            color=color,
            linestyle=ls,
            linewidth=1.8,
            label=f"{key} ({row['PR_AUC']:.3f})",
        )

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1)
    axes[0].set_title("Validation ROC Curves (All 9 Models)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(fontsize=7.5, loc="lower right")

    baseline_pr = float(np.mean(y_val))
    axes[1].axhline(baseline_pr, color="black", linestyle="--", alpha=0.4, linewidth=1, label=f"No-Skill ({baseline_pr:.4f})")
    axes[1].set_title("Validation Precision-Recall Curves (All 9 Models)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=7.5, loc="lower left")

    plt.tight_layout()
    plt.savefig(fig_dir / "07_stage5_roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # 3. 3x3 Confusion Matrix Grid
    algorithms = ["Logistic Regression", "Random Forest", "XGBoost"]
    strategies = ["Original", "Class Weight", "SMOTE"]
    fig, axes = plt.subplots(3, 3, figsize=(13, 11))

    for i, algo in enumerate(algorithms):
        for j, strat in enumerate(strategies):
            ax = axes[i, j]
            row = df_results[
                (df_results["Algorithm"] == algo) & (df_results["Strategy"] == strat)
            ].iloc[0]
            cm = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]])
            sns.heatmap(
                cm,
                annot=True,
                fmt=",d",
                cmap="Blues",
                cbar=False,
                ax=ax,
                xticklabels=["Pred 0", "Pred 1"],
                yticklabels=["True 0", "True 1"],
                annot_kws={"size": 10},
            )
            ax.set_title(
                f"{algo} | {strat}\nP={row['Precision']:.2f} R={row['Recall']:.2f} F1={row['F1']:.2f}",
                fontsize=9.5,
            )

    plt.tight_layout()
    plt.savefig(fig_dir / "08_stage5_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # 4. Imbalance Strategy Trade-off (Precision vs Recall scatter + F1/PR-AUC)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    markers = {"Original": "o", "Class Weight": "s", "SMOTE": "^"}

    for _, row in df_results.iterrows():
        axes[0].scatter(
            row["Recall"],
            row["Precision"],
            color=algo_colors[row["Algorithm"]],
            marker=markers[row["Strategy"]],
            s=110,
            label=f"{row['Algorithm']} | {row['Strategy']}",
        )
    axes[0].set_title("Precision vs. Recall Trade-off (Default 0.5 Threshold)")
    axes[0].set_xlabel("Recall (Fraud Detection Rate)")
    axes[0].set_ylabel("Precision (Alert Accuracy)")
    axes[0].set_xlim(0.55, 0.96)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].legend(fontsize=7.5, loc="lower left")

    sns.barplot(
        data=df_results,
        x="Algorithm",
        y="PR_AUC",
        hue="Strategy",
        palette=palette,
        ax=axes[1],
    )
    axes[1].set_title("PR-AUC Across Algorithms and Imbalance Strategies")
    axes[1].set_ylim(0.70, 0.92)
    axes[1].set_xlabel("")
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.3f", fontsize=8, padding=2)

    plt.tight_layout()
    plt.savefig(fig_dir / "09_stage5_imbalance_strategy_effect.png", dpi=150)
    plt.close(fig)


def run_stage5_evaluation() -> None:
    """Load Stage 4 results, print Stage 5 evaluation insights, and create plots."""
    df_results = pd.read_csv(REPORTS_DIR / "stage4_initial_models.csv")
    npz_data = np.load(REPORTS_DIR / "stage4_val_probs.npz")
    val_probs = {k: npz_data[k] for k in npz_data.files}

    dummy = compute_dummy_baseline(val_probs["y_val"])
    print("=" * 75)
    print("1. WHY ACCURACY ALONE IS INSUFFICIENT (ALL-ZERO DUMMY BASELINE)")
    print("=" * 75)
    print(
        f"  All-Zero Dummy -> Accuracy={dummy['Accuracy']:.4f} "
        f"| Precision={dummy['Precision']:.4f} | Recall={dummy['Recall']:.4f} "
        f"| F1={dummy['F1']:.4f} | TP={dummy['TP']} | FN={dummy['FN']}"
    )

    print("\n" + "=" * 75)
    print("2. FALSE POSITIVE & FALSE NEGATIVE ANALYSIS (VALIDATION, N=56,745)")
    print("=" * 75)
    fp_fn_cols = ["Algorithm", "Strategy", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1", "PR_AUC"]
    print(df_results[fp_fn_cols].round(4).to_string(index=False))

    print("\n" + "=" * 75)
    print("3. IMBALANCE STRATEGY DELTAS RELATIVE TO ORIGINAL BASELINE")
    print("=" * 75)
    deltas = summarize_imbalance_effects(df_results)
    print(deltas.round(4).to_string(index=False))

    generate_stage5_figures(df_results, val_probs)
    print(f"\nSaved 4 Stage 5 comparison figures to: {FIG_DIR}")


if __name__ == "__main__":
    run_stage5_evaluation()
