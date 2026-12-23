# Credit Risk Assessment System (Loan Default Prediction)

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![SHAP](https://img.shields.io/badge/Explainable%20AI-SHAP-2c5282)](https://shap.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **Credit Risk Assessment & Loan Default Prediction System** built with Python, `scikit-learn`, `imbalanced-learn`, `XGBoost`, `SHAP`, and `Streamlit`. Designed as a reproducible, portfolio-grade Machine Learning project demonstrating leakage-free pipelines, cost-sensitive threshold optimization, and applicant-level explainability.

> **Educational Disclaimer:** This project is an educational portfolio demonstration built on historical UCI German Credit data. It is **not** a production lending, underwriting, or automated credit-approval system.

---

## Business Problem & Objectives

In consumer lending, misclassifying credit risk carries asymmetric financial consequences:
- **False Negative (Actual `Bad` predicted as `Good`):** Approving a borrower who defaults leads to direct principal and interest loss (**5× cost** in the UCI German Credit cost matrix).
- **False Positive (Actual `Good` predicted as `Bad`):** Flagging or declining a creditworthy applicant results in lost lending revenue (**1× cost** in the UCI matrix).

Because of this asymmetry and the **70% Good / 30% Bad** class imbalance, optimizing for accuracy alone is misleading. This project aims to:
1. Audit and visualize applicant financial and demographic risk patterns.
2. Build a leakage-free preprocessing and feature-engineering pipeline.
3. Train, tune, and compare 7 model configurations using Stratified 5-Fold Cross-Validation.
4. Optimize the decision threshold on out-of-fold CV probabilities using the UCI cost matrix (`FN=5, FP=1`).
5. Explain global and individual predictions with **SHAP** (`TreeExplainer`).
6. Serve predictions and analytics in an interactive **Streamlit** dashboard.

---

## Dataset Information

- **Dataset:** UCI German Credit (`Data/credit_risk_loan_default_german_credit (1).csv`)
- **Records:** 1,000 applicants × 21 columns (20 input features + `credit_risk` target)
- **Target Distribution:** `Good` = 700 (70.0%), `Bad` = 300 (30.0%)
- **Data Quality:** 0 missing values, 0 duplicate rows, 7 numerical features, 13 categorical features (UCI `A*` codes mapped to human-readable labels in `src/config.py`).

---

## Project Architecture

```text
Loan Default MLPrediction/
├── Data/
│   └── credit_risk_loan_default_german_credit (1).csv
├── models/
│   ├── best_model.pkl               # Saved end-to-end Random Forest (SMOTE) pipeline
│   └── model_metadata.json          # Selected model config, metrics, and threshold
├── notebook/
│   └── Credit_Risk_Analysis.ipynb   # Initial exploratory notebook
├── reports/
│   ├── figures/                     # 11 generated EDA, evaluation, and SHAP charts
│   ├── eda_summary.json
│   ├── evaluation_report.txt
│   ├── global_feature_importance.csv
│   ├── model_comparison.csv
│   └── threshold_analysis_cv.csv
├── src/
│   ├── __init__.py
│   ├── config.py                    # Paths, random seed, UCI code mappings, cost constants
│   ├── eda.py                       # Phase 1: Data quality audit & EDA charts
│   ├── preprocessing.py             # Phase 2: Feature engineering & ColumnTransformer
│   ├── train.py                     # Phase 3: Stratified CV tuning & model selection
│   ├── evaluate.py                  # Phase 4: ROC/PR curves, confusion matrices, cost analysis
│   ├── explainability.py            # Phase 5: Global & local SHAP explanations
│   └── predict.py                   # Phase 6: Input validation & inference API
├── app.py                           # Phase 7: 6-section Streamlit dashboard
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## Methodology & Key Results

### 1. Data Preprocessing & Feature Engineering (`src/preprocessing.py`)
- **Stratified Split:** 800 training / 200 test records (`random_state=42`, preserving 30.0% `Bad` rate).
- **Stateless Domain Ratios (`FunctionTransformer`):**
  - `monthly_payment_estimate` = `credit_amount / duration_months`
  - `credit_per_existing_credit` = `credit_amount / existing_credits`
  - `age_to_duration_ratio` = `age_years / (duration_months / 12)`
- **ColumnTransformer:** `SimpleImputer` + `StandardScaler` for numerical features; `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` for categorical features.
- **Leakage Prevention:** All transformations and `SMOTE` oversampling run strictly inside `imblearn.pipeline.Pipeline` / `sklearn.pipeline.Pipeline` training folds.

### 2. Model Comparison (Stratified 5-Fold CV)

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test Recall (Bad @0.50) | Test Cost (@0.50) |
|---|---:|---:|---:|---:|---:|---:|
| **Random Forest (SMOTE)** | **0.8048 ± 0.0343** | **0.6553** | 0.7902 | 0.6286 | 0.5667 | 151 |
| Random Forest | 0.8009 ± 0.0342 | 0.6357 | 0.8032 | 0.6852 | 0.4333 | 181 |
| XGBoost | 0.7981 ± 0.0275 | 0.6166 | 0.7927 | 0.6892 | 0.6500 | 136 |
| Gradient Boosting | 0.7938 ± 0.0177 | 0.5995 | 0.7757 | 0.6533 | 0.5833 | 138 |
| Logistic Regression | 0.7838 ± 0.0468 | 0.6126 | 0.8063 | 0.6286 | 0.8167 | 101 |
| Logistic Regression (SMOTE) | 0.7834 ± 0.0496 | 0.6209 | 0.8001 | 0.6160 | 0.8000 | 101 |
| Decision Tree | 0.7054 ± 0.0756 | 0.4780 | 0.7298 | 0.5291 | 0.6167 | 167 |

### 3. Cost-Sensitive Threshold Optimization
Using out-of-fold CV probabilities on `X_train` with the UCI cost matrix (`FN=5, FP=1`), the optimal threshold for `Random Forest (SMOTE)` is **`0.30`**:
- **At `0.50`:** Accuracy = `76.5%`, Bad Recall = `56.7%`, Total UCI Cost = `151` (`0.755`/applicant)
- **At `0.30`:** Accuracy = `63.5%`, Bad Recall = `86.7%` (52/60 defaults caught), Total UCI Cost = `105` (`0.525`/applicant — **30.5% cost reduction**)

### 4. Explainable AI (`src/explainability.py`)
Top 5 global drivers by Mean `|SHAP|` on the test set:
1. Checking Account Status: No checking account
2. Checking Account Status: `< 0 DM`
3. Loan Duration (Months)
4. Savings Account / Bonds: `< 100 DM`
5. Credit History: Critical account / other credits existing

---

## Running Locally (Windows PowerShell)

```powershell
# 1. Activate virtual environment
.\venv\Scripts\Activate.ps1

# 2. Install dependencies (if setting up fresh)
pip install -r requirements.txt

# 3. (Optional) Re-run the full ML pipeline
python -m src.eda
python -m src.train
python -m src.evaluate
python -m src.explainability

# 4. Launch the Streamlit dashboard
streamlit run app.py
```

---

## Limitations & Future Improvements

- **Historical Dataset:** Data originates from 1994 German credit records (amounts in Deutsche Marks) and does not reflect modern macroeconomic conditions.
- **Uncalibrated Probabilities:** SMOTE alters class priors during training; future work could apply `CalibratedClassifierCV` (isotonic or Platt scaling) to produce calibrated default probabilities.
- **Testing & CI:** Add `pytest` unit tests for `src/preprocessing.py` and `src/predict.py` with GitHub Actions CI.
- **Deployment:** Ready for free hosting on [Streamlit Community Cloud](https://streamlit.io/cloud) by connecting the GitHub repository and pointing to `app.py`.
