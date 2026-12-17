"""Stage 6: Hyperparameter Optimization with Stratified Cross-Validation."""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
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
FIG_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"


def clean_param_dict(params: Dict[str, Any]) -> Dict[str, Any]:
    """Strip pipeline step prefix for concise reporting."""
    return {
        k.replace("classifier__", ""): (
            int(v) if isinstance(v, np.integer)
            else float(v) if isinstance(v, np.floating)
            else v
        )
        for k, v in params.items()
    }


def run_stage6_optimization() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run Stratified CV hyperparameter search on Train and compare on Validation."""
    df, _ = load_and_clean_data(drop_duplicates=True)
    splits = split_data(df)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    spw = compute_scale_pos_weight(y_train)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    search_specs: List[Dict[str, Any]] = [
        {
            "algorithm": "Logistic Regression",
            "strategy_key": "original",
            "strategy_label": "Original",
            "estimator": LogisticRegression(
                solver="liblinear",
                max_iter=1000,
                random_state=RANDOM_STATE,
            ),
            "search_type": "grid",
            "param_grid": {
                "classifier__alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
                "classifier__l1_ratio": [0.0, 1.0],
            },
        },
        {
            "algorithm": "Random Forest",
            "strategy_key": "class_weight",
            "strategy_label": "Class Weight",
            "estimator": RandomForestClassifier(
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "search_type": "random",
            "n_iter": 8,
            "param_distributions": {
                "classifier__n_estimators": [100, 150, 200],
                "classifier__max_depth": [10, 15, 20, None],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
            },
        },
        {
            "algorithm": "Random Forest",
            "strategy_key": "smote",
            "strategy_label": "SMOTE",
            "estimator": RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "search_type": "random",
            "n_iter": 6,
            "param_distributions": {
                "classifier__n_estimators": [100, 150],
                "classifier__max_depth": [12, 18, None],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
            },
        },
        {
            "algorithm": "XGBoost",
            "strategy_key": "original",
            "strategy_label": "Original",
            "estimator": XGBClassifier(
                base_score=0.5,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "search_type": "random",
            "n_iter": 15,
            "param_distributions": {
                "classifier__learning_rate": [0.03, 0.05, 0.1, 0.2],
                "classifier__max_depth": [3, 4, 5, 6, 8],
                "classifier__n_estimators": [100, 150, 200, 300],
                "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
            },
        },
        {
            "algorithm": "XGBoost",
            "strategy_key": "class_weight",
            "strategy_label": "Class Weight",
            "estimator": XGBClassifier(
                scale_pos_weight=spw,
                base_score=0.5,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "search_type": "random",
            "n_iter": 15,
            "param_distributions": {
                "classifier__learning_rate": [0.03, 0.05, 0.1, 0.2],
                "classifier__max_depth": [3, 4, 5, 6, 8],
                "classifier__n_estimators": [100, 150, 200, 300],
                "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
            },
        },
    ]

    results: List[Dict[str, Any]] = []
    tuned_pipelines: Dict[str, Any] = {}
    val_probs: Dict[str, np.ndarray] = {"y_val": y_val.to_numpy()}

    for spec in search_specs:
        key = f"{spec['algorithm']} | {spec['strategy_label']}"
        pipeline = build_model_pipeline(
            estimator=spec["estimator"],
            imbalance_strategy=spec["strategy_key"],
            scaler_type="robust",
            random_state=RANDOM_STATE,
        )

        if spec["search_type"] == "grid":
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=spec["param_grid"],
                scoring="average_precision",
                cv=cv,
                n_jobs=1,
                refit=True,
            )
        else:
            search = RandomizedSearchCV(
                estimator=pipeline,
                param_distributions=spec["param_distributions"],
                n_iter=spec["n_iter"],
                scoring="average_precision",
                cv=cv,
                random_state=RANDOM_STATE,
                n_jobs=1,
                refit=True,
            )

        print(f"Starting hyperparameter search: {key} ...")
        t0 = time.perf_counter()
        search.fit(X_train, y_train)
        search_time = time.perf_counter() - t0

        best_pipe = search.best_estimator_
        y_pred = best_pipe.predict(X_val)
        y_prob = best_pipe.predict_proba(X_val)[:, 1]
        metrics = compute_classification_metrics(y_val, y_pred, y_prob)

        best_params_clean = clean_param_dict(search.best_params_)
        tuned_pipelines[key] = best_pipe
        val_probs[key] = y_prob.astype(np.float32)

        row = {
            "Algorithm": spec["algorithm"],
            "Strategy": spec["strategy_label"],
            "CV_PR_AUC": float(search.best_score_),
            "Search_Time_Sec": round(search_time, 2),
            "Best_Params": json.dumps(best_params_clean),
            **metrics,
        }
        results.append(row)
        print(
            f"Done: {key:<34s} | CV_PR-AUC={search.best_score_:.4f} | "
            f"Val PR-AUC={metrics['PR_AUC']:.4f} F1={metrics['F1']:.4f} "
            f"Prec={metrics['Precision']:.4f} Rec={metrics['Recall']:.4f} "
            f"({search_time:.1f}s) | Params={best_params_clean}"
        )

    tuned_df = pd.DataFrame(results)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    tuned_df.to_csv(REPORTS_DIR / "stage6_tuned_models.csv", index=False)
    np.savez_compressed(REPORTS_DIR / "stage6_val_probs.npz", **val_probs)
    joblib.dump(tuned_pipelines, MODELS_DIR / "stage6_tuned_pipelines.joblib")

    plot_initial_vs_tuned(tuned_df)
    return tuned_df, tuned_pipelines


def plot_initial_vs_tuned(tuned_df: pd.DataFrame) -> None:
    """Compare Stage 4 initial models vs Stage 6 tuned models on Validation set."""
    init_df = pd.read_csv(REPORTS_DIR / "stage4_initial_models.csv")
    merged = tuned_df.merge(
        init_df,
        on=["Algorithm", "Strategy"],
        suffixes=("_Tuned", "_Initial"),
    )
    merged["Model"] = merged["Algorithm"] + "\n(" + merged["Strategy"] + ")"

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    for ax, metric in zip(axes, ["PR_AUC", "F1"]):
        plot_df = pd.melt(
            merged[["Model", f"{metric}_Initial", f"{metric}_Tuned"]],
            id_vars="Model",
            var_name="Stage",
            value_name=metric,
        )
        plot_df["Stage"] = plot_df["Stage"].replace(
            {f"{metric}_Initial": "Initial (Stage 4)", f"{metric}_Tuned": "Tuned (Stage 6)"}
        )
        sns.barplot(
            data=plot_df,
            x="Model",
            y=metric,
            hue="Stage",
            palette={"Initial (Stage 4)": "#718096", "Tuned (Stage 6)": "#2b6cb0"},
            ax=ax,
        )
        ax.set_title(f"Validation {metric}: Initial vs. Hyperparameter-Tuned")
        ax.set_xlabel("")
        ax.set_ylim(0.70, 0.94)
        ax.tick_params(axis="x", labelsize=8.5)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.3f", fontsize=8, padding=2)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "10_stage6_initial_vs_tuned.png", dpi=150)
    plt.close(fig)

    print("\n" + "=" * 80)
    print("INITIAL (STAGE 4) VS TUNED (STAGE 6) VALIDATION COMPARISON")
    print("=" * 80)
    comp_cols = [
        "Algorithm",
        "Strategy",
        "PR_AUC_Initial",
        "PR_AUC_Tuned",
        "F1_Initial",
        "F1_Tuned",
        "Precision_Tuned",
        "Recall_Tuned",
    ]
    print(merged[comp_cols].round(4).to_string(index=False))


if __name__ == "__main__":
    run_stage6_optimization()
