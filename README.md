# Credit Card Fraud Detection System

Academic Machine Learning Final-Term Project implementing, comparing, tuning, and deploying supervised binary classification models for credit card fraud detection under severe class imbalance.

## Dataset

- **Credit Card Fraud Detection (ULB):** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- **Raw Dataset:** `284,807` transactions (`284,315` legitimate, `492` fraudulent — `0.1727%`), `30` numerical input features (`Time`, `V1`–`V28` PCA components, `Amount`), and binary target `Class`.
- Download `creditcard.csv` from Kaggle and place it at `data/creditcard.csv` (excluded from Git via `.gitignore`).

## Project Structure

```text
credit-card-fraud-detection/
├── data/                       # Dataset directory (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb            # Stage 1 & 2: Inspection & EDA
│   ├── 02_preprocessing.ipynb  # Stage 3: Cleaning, stratified splits & pipelines
│   ├── 03_model_training.ipynb # Stage 4 & 6: Initial training & CV tuning
│   └── 04_model_evaluation.ipynb # Stage 5, 7 & 8: Evaluation, thresholds & test
├── src/
│   ├── eda.py                  # Stage 2 EDA stats and figures
│   ├── preprocessing.py        # Stage 3 deduplication, splitting, scaling & SMOTE pipelines
│   ├── train_initial.py        # Stage 4 9-model benchmark (3 algos x 3 strategies)
│   ├── evaluation.py           # Stage 5 evaluation metrics & comparison visualizations
│   ├── tune_models.py          # Stage 6 Stratified 3-fold CV hyperparameter optimization
│   ├── threshold_tuning.py     # Stage 7 Validation decision threshold optimization
│   └── final_evaluation.py     # Stage 8 single untouched test evaluation & model export
├── models/
│   └── final_fraud_model.joblib # Saved RobustScaler + tuned XGBoost pipeline & metadata
├── app/
│   └── streamlit_app.py        # Stage 9 Streamlit web application (Sections A-D)
├── reports/
│   ├── figures/                # 13 generated EDA & evaluation charts
│   ├── stage4_initial_models.csv
│   ├── stage6_tuned_models.csv
│   ├── stage7_optimal_thresholds.csv
│   ├── stage8_final_test_metrics.csv
│   └── project_report.md       # Stage 10 academic project report
├── requirements.txt
├── README.md
└── .gitignore
```

## Environment Setup & Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **macOS Apple Silicon (`arm64`) Note for XGBoost:** `xgboost` requires `libomp.dylib`. If OpenMP is not installed under `/opt/homebrew/opt/libomp`, install it via ARM64 Homebrew (`brew install libomp`) or configure `libxgboost.dylib` to resolve the `libomp.dylib` shipped with `scikit-learn`.

## Reproducing the Pipeline (Stages 2–8)

Run each stage sequentially from the project root:

```bash
python -m src.eda
python -m src.preprocessing
python -m src.train_initial
python -m src.evaluation
python -m src.tune_models
python -m src.threshold_tuning
python -m src.final_evaluation
```

## Running the Streamlit Web Application

```bash
streamlit run app/streamlit_app.py
```

The application includes four sections:
- **A. Dashboard:** Dataset statistics, class imbalance chart, and final model KPIs.
- **B. Fraud Prediction:** 30-feature single-transaction inference form (with Validation sample presets and Training medians), live probability output, threshold classification, and PCA/risk-assessment limitations notice.
- **C. Model Comparison:** Interactive tabs displaying Stage 4–8 tables, ROC/PR curves, confusion matrices, and threshold curves.
- **D. About Project:** Problem definition, dataset characteristics, preprocessing methodology, and algorithms.

## Summary of Final Results

- **Selected Final Model:** Tuned `XGBoost | Original` (`max_depth=3`, `learning_rate=0.2`, `n_estimators=150`, `subsample=0.7`, `base_score=0.5`, threshold `0.50`).
- **Validation (`N=56,745`, 94 frauds):** Precision `0.9639`, Recall `0.8511`, F1 `0.9040`, PR-AUC `0.8822`, ROC-AUC `0.9747` (`TP=80, FP=3, FN=14`).
- **Untouched Test (`N=56,746`, 95 frauds):** Precision `0.9595`, Recall `0.7474`, F1 `0.8402`, PR-AUC `0.8248`, ROC-AUC `0.9664` (`TP=71, FP=3, FN=24`).
