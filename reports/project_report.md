# Credit Card Fraud Detection System — Academic Project Report

## 1. Introduction

Electronic payment systems process millions of daily card transactions, making automated real-time fraud detection critical for financial institutions and cardholders. Unlike standard classification tasks, credit card fraud detection exhibits extreme class imbalance, high cost asymmetry between missed fraud and false alarms, and strict privacy constraints on transaction attributes.

This project develops, evaluates, and compares three supervised machine learning algorithms—**Logistic Regression**, **Random Forest**, and **XGBoost**—across three imbalance-handling strategies (**Original**, **Class Weighting**, and **SMOTE**) on the Université Libre de Bruxelles (ULB) Credit Card Fraud dataset, followed by hyperparameter tuning, decision threshold optimization, single-pass evaluation on an untouched test set, and deployment into a functional Streamlit web application.

---

## 2. Problem Definition

The task is formulated as a **supervised binary classification** problem:

- **Input space:** 30 numerical transaction features (`Time`, `V1`–`V28`, `Amount`).
- **Target variable (`Class`):**
  - `Class = 0`: Legitimate transaction
  - `Class = 1`: Fraudulent transaction
- **Output objective:** Estimate the conditional fraud probability $P(\text{Class}=1 \mid x)$ for a single transaction and assign a binary risk decision using a justified decision threshold $\tau$.

Because fewer than $0.2\%$ of transactions are fraudulent, overall Accuracy is misleading; model selection prioritizes **Precision**, **Recall**, **F1-score**, and **Precision-Recall AUC (PR-AUC)**, balancing financial loss from False Negatives (missed fraud) against customer friction from False Positives (legitimate transactions blocked).

---

## 3. Dataset Description

**Source:** [Credit Card Fraud Detection (ULB) on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- **Raw dimensions:** `284,807` rows × `31` columns (`30` `float64` features, `1` `int64` target `Class`).
- **Raw class distribution:**
  - Legitimate (`Class = 0`): `284,315` (`99.8273%`)
  - Fraudulent (`Class = 1`): `492` (`0.1727%`)
- **Feature structure:**
  - `Time`: Seconds elapsed since the first transaction in the dataset (`0.0` to `172,792.0` s, covering `48.00` hours).
  - `Amount`: Transaction amount in EUR (`0.00` to `25,691.16`).
  - `V1`–`V28`: 28 anonymized features generated via Principal Component Analysis (PCA) for confidentiality. The original domain meanings of these components are unavailable.
- **Missing values & duplicates:** `0` missing values across all columns; `1,081` exact duplicate rows (`1,062` in `Class = 0`, `19` in `Class = 1`), with `0` feature-identical groups holding conflicting class labels.

---

## 4. Exploratory Data Analysis

Statistical summaries and visualizations were generated via `src/eda.py` and `notebooks/01_eda.ipynb` (saved in `reports/figures/01_*.png` through `05_*.png`).

### Key Findings

1. **Severe Skewness & Scale Mismatch:**
   - `Amount` has overall mean `88.35`, standard deviation `250.12`, median `22.00`, maximum `25,691.16`, and skewness `16.98`.
   - `V1`–`V28` are zero-centered (`mean` $\approx 0$, `std` between `0.3301` and `1.9587`), though extreme values span `[-113.74, +120.59]`.
2. **Class-Wise `Amount` Behavior:**
   - Legitimate transactions have a higher median (`22.00` EUR, IQR `5.65`–`77.05`, `1,798` zero-amount records) and lower mean (`88.29` EUR).
   - Fraudulent transactions have a lower median (`9.25` EUR, 25th percentile `1.00`, `27` zero-amount records) reflecting small card-testing charges, yet a higher mean (`122.21` EUR, 95th percentile `640.91`, max `2,125.87`) due to high-value fraud tails.
3. **Class-Wise `Time` Behavior:**
   - Legitimate transactions show clear daytime peaks and nighttime troughs over the 48-hour cycle, whereas fraudulent transactions remain relatively more active during low-volume hours (elevating hourly fraud rate at night).
4. **Discriminative PCA Features:**
   - Strongest Pearson correlations with `Class`: `V17 (-0.3265)`, `V14 (-0.3025)`, `V12 (-0.2606)`, `V10 (-0.2169)`, `V16 (-0.1965)`, `V3 (-0.1930)`, `V7 (-0.1873)`, `V11 (+0.1549)`, and `V4 (+0.1334)`.
   - `Amount (+0.0056)` and `Time (-0.0123)` show negligible linear correlation alone.
   - Mean shifts in top PCA features are pronounced (e.g., `V14` mean `+0.0121` for legitimate vs. `-6.9717` for fraud; `V17` mean `+0.0115` vs. `-6.6658`).

---

## 5. Data Preprocessing

Implemented in `src/preprocessing.py` and verified in `notebooks/02_preprocessing.ipynb` with strict data-leakage prevention:

1. **Deduplication Before Splitting:**
   - Removed the `1,081` exact duplicate rows before splitting so identical records cannot appear simultaneously in training and validation/test sets.
   - Clean dataset: **`283,726` unique rows** (`283,253` legitimate, `473` fraudulent — `0.1667%`).
2. **Stratified 60% / 20% / 20% Split (`random_state=42`):**
   - **Train:** `170,235` rows (`169,951` Legit, `284` Fraud — `0.1668%`)
   - **Validation:** `56,745` rows (`56,651` Legit, `94` Fraud — `0.1657%`)
   - **Untouched Test:** `56,746` rows (`56,651` Legit, `95` Fraud — `0.1674%`)
   - Zero index overlap verified across all three partitions.
3. **Feature Scaling (`RobustScaler` on `Time` & `Amount`):**
   - Because `V1`–`V28` are already PCA-transformed, no secondary PCA was performed.
   - `ColumnTransformer` applies `RobustScaler()` (median and IQR-based) exclusively to `Time` and `Amount` while passing `V1`–`V28` through unchanged. Comparing `RobustScaler` vs. `StandardScaler` on `X_train` confirmed that `RobustScaler` preserves median `0.0000` without distortion from extreme `Amount` outliers (`max` scaled `273.10`, `std = 3.4279`).
   - All scalers are encapsulated inside `imblearn.pipeline.Pipeline` and fit solely on training folds.

---

## 6. Methodology

### Algorithms

1. **Logistic Regression:** Linear probabilistic baseline modeling log-odds of fraud; sensitive to feature scaling and class priors.
2. **Random Forest:** Bagging ensemble of decorrelated decision trees reducing variance on nonlinear boundaries.
3. **XGBoost:** Sequential gradient-boosted decision trees optimizing regularized logistic loss. (In `XGBoost 3.4.1`, setting `base_score=0.5` instead of auto-estimated prior `0.00167` proved critical to avoid Newton-step instability under extreme imbalance.)

### Imbalance-Handling Strategies

All three algorithms were evaluated under three conditions using identical splits:

- **Experiment A — Original:** Unmodified training class ratio (`598.42 : 1`).
- **Experiment B — Class Weighting:** `class_weight='balanced'` for Logistic Regression and Random Forest; `scale_pos_weight = 598.42` (computed strictly on `y_train`) for XGBoost.
- **Experiment C — SMOTE:** Synthetic Minority Over-sampling Technique inside `imblearn.pipeline.Pipeline`, balancing training folds (`169,951 : 169,951`) while keeping Validation and Test distributions completely unaltered.

---

## 7. Model Development

All 9 primary combinations were trained on `Train` (`170,235` rows) and evaluated on `Validation` (`56,745` rows, `94` frauds) via `src/train_initial.py`:

| Algorithm | Strategy | Precision | Recall | F1 | PR-AUC | ROC-AUC | Accuracy | TP | FP | FN | Fit Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Original | 0.8857 | 0.6596 | 0.7561 | 0.8027 | 0.9757 | 0.9993 | 62 | 8 | 32 | 0.43 |
| Logistic Regression | Class Weight | 0.0539 | 0.9043 | 0.1017 | 0.7860 | 0.9790 | 0.9735 | 85 | 1493 | 9 | 0.70 |
| Logistic Regression | SMOTE | 0.0502 | 0.9043 | 0.0951 | 0.7881 | 0.9774 | 0.9715 | 85 | 1608 | 9 | 1.58 |
| Random Forest | Original | 0.9383 | 0.8085 | 0.8686 | 0.8773 | 0.9509 | 0.9996 | 76 | 5 | 18 | 26.64 |
| Random Forest | Class Weight | 0.9186 | 0.8404 | 0.8778 | 0.8767 | 0.9556 | 0.9996 | 79 | 7 | 15 | 10.01 |
| Random Forest | SMOTE | **0.9524** | 0.8511 | **0.8989** | 0.8843 | 0.9628 | 0.9997 | 80 | 4 | 14 | 54.94 |
| XGBoost | Original | 0.9518 | 0.8404 | 0.8927 | **0.8867** | 0.9771 | 0.9997 | 79 | 4 | 15 | 0.91 |
| XGBoost | Class Weight | 0.9195 | 0.8511 | 0.8840 | 0.8784 | 0.9710 | 0.9996 | 80 | 7 | 14 | 0.95 |
| XGBoost | SMOTE | 0.8182 | **0.8617** | 0.8394 | 0.8856 | 0.9759 | 0.9995 | 81 | 18 | 13 | 1.82 |

---

## 8. Hyperparameter Optimization

Implemented in `src/tune_models.py` using **Stratified 3-Fold Cross-Validation** (`scoring='average_precision'`) strictly on `Train` (`170,235` rows), keeping `Validation` and `Test` unseen during CV:

- **Logistic Regression (`Original`, `GridSearchCV`):** Searched `alpha` (`[0.01, 0.1, 1.0, 10.0, 100.0]`, equivalent to `1/C` in `scikit-learn 1.10`) and `l1_ratio` (`[0.0, 1.0]`, L2 vs. L1). Best: `alpha=10.0`, `l1_ratio=0.0` (`CV PR-AUC = 0.7407`, `Val PR-AUC = 0.8008`, `Val F1 = 0.7531`).
- **Random Forest (`Class Weight`, `RandomizedSearchCV`, 8 iterations):** Best: `n_estimators=200`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=1` (`CV PR-AUC = 0.8249`, `Val PR-AUC = 0.8787`, `Val F1 = 0.8778`, `226.3s`).
- **Random Forest (`SMOTE`, `RandomizedSearchCV`, 6 iterations):** Best: `n_estimators=150`, `max_depth=None`, `min_samples_split=2`, `min_samples_leaf=4` (`CV PR-AUC = 0.8221`, `Val PR-AUC = 0.8800`, `Val F1 = 0.8571`, `689.2s`).
- **XGBoost (`Original`, `RandomizedSearchCV`, 15 iterations):** Best: `learning_rate=0.2`, `max_depth=3`, `n_estimators=150`, `subsample=0.7` (`CV PR-AUC = 0.8339`, `Val PR-AUC = 0.8822`, **`Val F1 = 0.9040`**, `Val Prec = 0.9639`, `Val Rec = 0.8511`, `TP=80, FP=3, FN=14`, `46.1s`).
- **XGBoost (`Class Weight`, `RandomizedSearchCV`, 15 iterations):** Best: `learning_rate=0.2`, `max_depth=3`, `n_estimators=150`, `subsample=0.7` (`CV PR-AUC = 0.8347`, `Val PR-AUC = 0.8754`, `Val F1 = 0.7980`, `Val Prec = 0.7431`, `Val Rec = 0.8617`, `TP=81, FP=28, FN=13`, `53.8s`).

Shallower trees (`max_depth=3`) and stochastic subsampling (`subsample=0.7`) reduced overfitting in `XGBoost | Original`, lifting Validation F1 from `0.8927` to `0.9040` and Precision from `0.9518` to `0.9639`.

---

## 9. Model Evaluation and Comparison

### Why Accuracy Alone Fails
An all-zero dummy classifier on Validation (`56,745` rows) achieves **99.83% Accuracy** (`56,651 / 56,745`) while catching **0 of 94 frauds** (`Recall = 0.0000`, `F1 = 0.0000`). Conversely, `Logistic Regression | Class Weight` drops to `97.35%` Accuracy due to `1,493` False Positives even though it catches `85` frauds (`90.43%` Recall).

### Effect of Imbalance Strategies
Balancing training priors does **not** universally improve performance:
- In **Logistic Regression**, Class Weighting and SMOTE boosted Recall (`0.6596` → `0.9043`) but collapsed Precision (`0.8857` → `0.0539` / `0.0502`), producing `1,493` and `1,608` false alarms and slightly reducing PR-AUC (`0.8027` → `0.7860` / `0.7881`).
- In **Random Forest**, SMOTE improved all initial Validation metrics (`F1: 0.8686 → 0.8989`, `PR-AUC: 0.8773 → 0.8843`), though at high training cost (`54.94s` vs. `<1s` for XGBoost).
- In **XGBoost**, Original data preserved well-calibrated probabilities and achieved the highest initial `PR-AUC` (`0.8867`) and tuned `F1` (`0.9040`).

### Decision Threshold Optimization (Stage 7)
Sweeping thresholds `0.05`–`0.95` on Validation probabilities with objective **Maximize F1 subject to `Precision >= 0.85`** (`src/threshold_tuning.py`):
- `Logistic Regression | Original`: `0.50` → **`0.42`** (`F1: 0.7531 → 0.7929`, `TP=67, FP=8, FN=27`).
- `Random Forest | Class Weight`: `0.50` → **`0.62`** (`F1: 0.8778 → 0.8864`, `TP=78, FP=4, FN=16`).
- `Random Forest | SMOTE`: `0.50` → **`0.67`** (`F1: 0.8571 → 0.8778`, `TP=79, FP=7, FN=15`).
- `XGBoost | Class Weight`: `0.50` → **`0.92`** (`F1: 0.7980 → 0.8743`, cutting FP from `28` to `9`).
- `XGBoost | Original`: Optimal threshold remained **`0.50`** (`F1 = 0.9040`, `Prec = 0.9639`, `Rec = 0.8511`, `TP=80, FP=3, FN=14`).

### Final Model Selection & Untouched Test Evaluation (Stage 8)
**Selected Model:** Tuned `XGBoost | Original` with threshold `0.50` (`models/final_fraud_model.joblib`), chosen for achieving the highest Validation F1 (`0.9040`) and Precision (`0.9639`), top tuned PR-AUC (`0.8822`), well-calibrated probabilities, and 15× lower tuning cost than Random Forest + SMOTE.

Evaluated **once** on the untouched Test split (`56,746` rows, `95` frauds):

| Split | Threshold | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation (`N=56,745`) | 0.50 | 0.9997 | 0.9639 | 0.8511 | 0.9040 | 0.9747 | 0.8822 | 56,648 | 3 | 14 | 80 |
| Untouched Test (`N=56,746`) | 0.50 | 0.9995 | 0.9595 | 0.7474 | 0.8402 | 0.9664 | 0.8248 | 56,648 | 3 | 24 | 71 |

Precision remained stable (`0.9595`, only `3` False Positives out of `56,651` legitimate transactions), while Recall shifted from `0.8511` to `0.7474` (`FN = 24` vs. `14`) due to small minority sample variance (~95 frauds per 20% split) and validation-selection optimism. Per strict anti-leakage protocol, no post-test re-tuning was performed.

---

## 10. Web Application

Implemented in `app/streamlit_app.py` and verified end-to-end via Streamlit `AppTest` across all four sections:

- **A. Dashboard:** Dataset metrics, class imbalance figure (`01_class_distribution.png`), and Validation/Test KPIs of the selected model.
- **B. Fraud Prediction:** Single-transaction form preserving exact 30-feature order (`Time`, `V1`–`V28`, `Amount`) and `float` dtypes, backed directly by `models/final_fraud_model.joblib`. Includes presets from Validation (legitimate sample predicting `0.00%` / `Class 0`, and detected fraud sample predicting `96.83%` / `Class 1`) plus Training medians, alongside clear notices that predictions represent model-based risk scores rather than confirmed fraud and that `V1`–`V28` lack original semantic meanings due to PCA anonymization.
- **C. Model Comparison:** Interactive tabs presenting Stage 4–8 CSV comparison tables and figures (`06_` through `13_`).
- **D. About Project:** Summary of problem formulation, ULB dataset, preprocessing, imbalance strategies, and evaluation methodology.

---

## 11. Conclusion

This project demonstrates that effective fraud detection under severe class imbalance (`0.167%`) requires leakage-free preprocessing, imbalance-aware evaluation (`PR-AUC`, `F1`, `Precision`, `Recall`), careful numerical configuration (`base_score=0.5` in XGBoost 3.x), and algorithm-specific threshold calibration. Contrary to common assumptions, oversampling (SMOTE) and class weighting did not universally outperform training on the original class distribution: while SMOTE benefited Random Forest, regularized `XGBoost | Original` delivered the strongest overall precision-recall balance and computational efficiency, achieving `95.95%` Precision, `74.74%` Recall, `0.8402` F1-score, and `0.8248` PR-AUC on the untouched test set, and was successfully integrated into a functional Streamlit risk-assessment application.
