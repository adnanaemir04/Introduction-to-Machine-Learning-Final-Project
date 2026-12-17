"""Stage 9: Credit Card Fraud Detection System — Streamlit Web Application."""

from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "final_fraud_model.joblib"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"

st.set_page_config(
    page_title="Credit Card Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def load_model_bundle() -> Dict[str, Any]:
    """Load the persisted final model pipeline and metadata."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_report_csv(filename: str) -> pd.DataFrame:
    """Load experimental evaluation CSV generated in Stages 4-8."""
    return pd.read_csv(REPORTS_DIR / filename)


def render_dashboard(bundle: Dict[str, Any]) -> None:
    """Section A: Dashboard with project overview, dataset stats, and model summary."""
    st.title("Credit Card Fraud Detection System")
    st.markdown(
        "An academic machine learning system comparing **Logistic Regression**, "
        "**Random Forest**, and **XGBoost** across **Original**, **Class Weighting**, "
        "and **SMOTE** imbalance strategies on the ULB Credit Card Fraud dataset."
    )

    st.subheader("Dataset Overview (ULB Credit Card Fraud)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw Transactions", "284,807")
    c2.metric("Unique Transactions", "283,726", delta="-1,081 duplicates removed")
    c3.metric("Unique Frauds (Class=1)", "473", delta="0.1667% of clean data", delta_color="off")
    c4.metric("Input Features", "30", delta="Time, V1-V28 (PCA), Amount", delta_color="off")

    st.divider()
    col_left, col_right = st.columns([1.2, 1.0])

    with col_left:
        st.subheader("Class Distribution Visualization")
        class_fig = FIG_DIR / "01_class_distribution.png"
        if class_fig.exists():
            st.image(
                str(class_fig),
                caption="Extreme class imbalance in the ULB dataset (99.83% Legitimate vs. 0.17% Fraudulent).",
                width="stretch",
            )

    with col_right:
        st.subheader("Selected Final Model Summary")
        test_m = bundle["test_metrics"]
        val_m = bundle["val_metrics"]
        st.info(
            f"**Model:** {bundle['model_name']}\n\n"
            f"**Preprocessing:** RobustScaler on `Time` & `Amount`; `V1`–`V28` passthrough\n\n"
            f"**Decision Threshold:** `{bundle['threshold']:.2f}` (selected on Validation)"
        )
        m1, m2 = st.columns(2)
        m1.metric("Untouched Test PR-AUC", f"{test_m['PR_AUC']:.4f}", delta=f"Val: {val_m['PR_AUC']:.4f}", delta_color="off")
        m2.metric("Untouched Test ROC-AUC", f"{test_m['ROC_AUC']:.4f}", delta=f"Val: {val_m['ROC_AUC']:.4f}", delta_color="off")
        m3, m4 = st.columns(2)
        m3.metric("Untouched Test Precision", f"{test_m['Precision']:.4f}", delta=f"FP = {test_m['FP']}", delta_color="off")
        m4.metric("Untouched Test Recall", f"{test_m['Recall']:.4f}", delta=f"TP = {test_m['TP']} / 95", delta_color="off")


def _set_form_values(values: Dict[str, float], feature_columns: list[str]) -> None:
    """Populate Streamlit session_state input keys from a feature dictionary."""
    for col in feature_columns:
        st.session_state[f"feat_{col}"] = float(values[col])


def render_fraud_prediction(bundle: Dict[str, Any]) -> None:
    """Section B: Single-transaction risk prediction using the actual trained pipeline."""
    st.title("Single-Transaction Fraud Prediction")
    st.markdown(
        "Enter the 30 numerical transaction features below—or load a reference sample from the "
        "held-out **Validation** split—to obtain a live risk prediction from the trained "
        f"**{bundle['model_name']}** pipeline."
    )

    feature_columns = bundle["feature_columns"]
    medians = bundle["feature_medians"]
    samples = bundle["sample_transactions"]

    # Initialize session defaults once
    for col in feature_columns:
        key = f"feat_{col}"
        if key not in st.session_state:
            st.session_state[key] = float(medians[col])

    b1, b2, b3 = st.columns(3)
    if b1.button("Load Legitimate Sample (Validation)", width="stretch"):
        _set_form_values(samples["Legitimate Sample (Validation)"], feature_columns)
    if b2.button("Load Fraudulent Sample (Validation)", width="stretch"):
        _set_form_values(samples["Fraudulent Sample (Validation)"], feature_columns)
    if b3.button("Reset to Training Medians", width="stretch"):
        _set_form_values(medians, feature_columns)

    with st.form("single_tx_form"):
        st.subheader("Primary Transaction Attributes")
        p1, p2 = st.columns(2)
        p1.number_input("Time (seconds since first transaction)", key="feat_Time", format="%.2f")
        p2.number_input("Amount (EUR)", key="feat_Amount", min_value=0.0, format="%.2f")

        st.subheader("Anonymized PCA Components (V1 – V28)")
        pca_cols = [f"V{i}" for i in range(1, 29)]
        for row_start in range(0, 28, 4):
            cols = st.columns(4)
            for idx, col_name in enumerate(pca_cols[row_start : row_start + 4]):
                cols[idx].number_input(col_name, key=f"feat_{col_name}", format="%.6f")

        submitted = st.form_submit_button("Run Fraud Risk Prediction", type="primary", width="stretch")

    if submitted:
        input_row = {col: float(st.session_state[f"feat_{col}"]) for col in feature_columns}
        input_df = pd.DataFrame([input_row], columns=feature_columns).astype(float)

        prob = float(bundle["pipeline"].predict_proba(input_df)[0, 1])
        threshold = float(bundle["threshold"])
        pred_class = int(prob >= threshold)

        st.divider()
        st.subheader("Prediction Result")
        r1, r2, r3 = st.columns(3)
        r1.metric("Predicted Class", f"{pred_class}")
        r2.metric("Fraud Probability", f"{prob * 100:.2f}%")
        status_label = "Fraudulent Risk Detected" if pred_class == 1 else "Legitimate Transaction"
        r3.metric("Status", status_label, delta=f"Threshold: {threshold:.2f}", delta_color="off")

        if pred_class == 1:
            st.error(
                f"**High Fraud Risk Alert (`Class = 1`)** — The estimated fraud probability "
                f"(`{prob:.4f}`) meets or exceeds the operational threshold (`{threshold:.2f}`)."
            )
        else:
            st.success(
                f"**Legitimate Transaction (`Class = 0`)** — The estimated fraud probability "
                f"(`{prob:.4f}`) is below the operational threshold (`{threshold:.2f}`)."
            )

    st.warning(
        "**Prediction Limitations & Interpretation Notice:**\n"
        "- This output is a **model-based statistical risk assessment**, not a confirmed fraud event; "
        "flagged transactions require standard issuer verification.\n"
        "- Features `V1`–`V28` are anonymized Principal Component Analysis (PCA) components whose "
        "original business meanings (merchant category, location, device, etc.) are unavailable, "
        "which restricts manual input intuition and feature-level causal interpretability."
    )


def render_model_comparison(bundle: Dict[str, Any]) -> None:
    """Section C: Experimental tables, curves, confusion matrices, and final model info."""
    st.title("Model Evaluation & Experimental Comparison")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Stage 4-5: 9 Initial Models",
            "Stage 6: Hyperparameter Tuning",
            "Stage 7: Threshold Optimization",
            "Stage 8: Final Untouched Test",
        ]
    )

    with tab1:
        st.subheader("Validation Performance Across 9 Algorithm × Imbalance Combinations")
        df_s4 = load_report_csv("stage4_initial_models.csv")
        st.dataframe(df_s4.round(4), width="stretch", hide_index=True)
        c1, c2 = st.columns(2)
        c1.image(str(FIG_DIR / "06_stage5_metrics_comparison.png"), width="stretch")
        c2.image(str(FIG_DIR / "07_stage5_roc_pr_curves.png"), width="stretch")
        st.image(str(FIG_DIR / "08_stage5_confusion_matrices.png"), width="stretch")

    with tab2:
        st.subheader("Stratified 3-Fold CV Tuning Results (Scoring: PR-AUC)")
        df_s6 = load_report_csv("stage6_tuned_models.csv")
        st.dataframe(df_s6.round(4), width="stretch", hide_index=True)
        st.image(str(FIG_DIR / "10_stage6_initial_vs_tuned.png"), width="stretch")

    with tab3:
        st.subheader("Decision Threshold Optimization on Validation Set (Max F1, Precision >= 0.85)")
        df_s7 = load_report_csv("stage7_optimal_thresholds.csv")
        st.dataframe(df_s7.round(4), width="stretch", hide_index=True)
        c1, c2 = st.columns(2)
        c1.image(str(FIG_DIR / "11_stage7_threshold_curves.png"), width="stretch")
        c2.image(str(FIG_DIR / "12_stage7_fp_fn_tradeoff.png"), width="stretch")

    with tab4:
        st.subheader(f"Selected Final Model: {bundle['model_name']} (Threshold = {bundle['threshold']:.2f})")
        df_s8 = load_report_csv("stage8_final_test_metrics.csv")
        st.dataframe(df_s8.round(4), width="stretch", hide_index=True)
        st.image(str(FIG_DIR / "13_stage8_final_test_evaluation.png"), width="stretch")
        st.markdown(
            "**Selection Rationale:** Tuned `XGBoost | Original` achieved the highest Validation F1 (`0.9040`) "
            "and Precision (`0.9639`) with only `3` false positives, strong PR-AUC (`0.8822`), and fast "
            "training/inference (`46.1s` CV search vs. `689.2s` for Random Forest + SMOTE). Evaluated once on the "
            "untouched Test split (`56,746` transactions, `95` frauds), it maintained `0.9595` Precision (`FP = 3`) "
            "with `0.7474` Recall (`TP = 71, FN = 24`), `0.8402` F1, `0.9664` ROC-AUC, and `0.8248` PR-AUC."
        )


def render_about_project() -> None:
    """Section D: Academic methodology, algorithms, preprocessing, and problem definition."""
    st.title("About the Project")
    st.markdown(
        """
### 1. Problem Definition
Credit card fraud detection is formulated as a **supervised binary classification** problem where `Class = 1` represents fraudulent transactions and `Class = 0` represents legitimate transactions.

### 2. Dataset (ULB Credit Card Fraud)
- **Source:** [Kaggle — Credit Card Fraud Detection (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Raw Size:** `284,807` transactions (`284,315` legitimate, `492` fraudulent — `0.1727%` fraud rate).
- **Cleaned Unique Records:** `283,726` transactions (`283,253` legitimate, `473` fraudulent) after removing `1,081` exact duplicate rows prior to splitting to prevent cross-split leakage.
- **Features:** `Time`, `Amount`, and 28 anonymized PCA components (`V1`–`V28`). No secondary PCA is applied.

### 3. Preprocessing & Leakage Prevention
- **Stratified Splitting:** `60% Train` (`170,235`), `20% Validation` (`56,745`), and `20% Untouched Test` (`56,746`), preserving the ~`0.167%` fraud ratio in each partition.
- **Scaling:** `RobustScaler` (median/IQR-based, resistant to `Amount` right-skewness of `16.98`) is fit **only on `Train`** for `Time` and `Amount` inside `ColumnTransformer`.

### 4. Algorithms & Experimental Matrix
Three supervised algorithms were evaluated across three imbalance-handling strategies (9 primary combinations):
1. **Logistic Regression** (linear baseline)
2. **Random Forest** (bagging ensemble)
3. **XGBoost** (sequential gradient boosting; `base_score=0.5` stabilized Newton steps under extreme imbalance)

**Imbalance Strategies:**
- **Original:** Unmodified training class distribution.
- **Class Weighting:** `class_weight='balanced'` (LR, RF) and `scale_pos_weight = 598.42` (XGBoost).
- **SMOTE:** Applied exclusively inside `imblearn.pipeline.Pipeline` during training/CV folds; validation and test distributions remain unaltered.
"""
    )


def main() -> None:
    bundle = load_model_bundle()
    st.sidebar.title("Navigation")
    section = st.sidebar.radio(
        "Select Section",
        [
            "A. Dashboard",
            "B. Fraud Prediction",
            "C. Model Comparison",
            "D. About Project",
        ],
    )
    st.sidebar.divider()
    st.sidebar.caption(f"Loaded Model: {bundle['model_name']}")
    st.sidebar.caption(f"Decision Threshold: {bundle['threshold']:.2f}")

    if section == "A. Dashboard":
        render_dashboard(bundle)
    elif section == "B. Fraud Prediction":
        render_fraud_prediction(bundle)
    elif section == "C. Model Comparison":
        render_model_comparison(bundle)
    else:
        render_about_project()


if __name__ == "__main__":
    main()
