"""Phase 2: Leakage-free data preprocessing and feature engineering pipeline."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import (
    DATA_PATH,
    RANDOM_STATE,
    TARGET_COL,
    TARGET_MAPPING,
    TEST_SIZE,
)

logger = logging.getLogger(__name__)

RAW_NUMERIC_COLS = [
    "duration_months",
    "credit_amount",
    "installment_rate_percent",
    "residence_since",
    "age_years",
    "existing_credits",
    "dependents",
]

ENGINEERED_NUMERIC_COLS = [
    "monthly_payment_estimate",
    "credit_per_existing_credit",
    "age_to_duration_ratio",
]

RAW_CATEGORICAL_COLS = [
    "checking_account_status",
    "credit_history",
    "purpose",
    "savings_account_bonds",
    "employment_since",
    "personal_status_sex",
    "other_debtors_guarantors",
    "property",
    "other_installment_plans",
    "housing",
    "job",
    "telephone",
    "foreign_worker",
]

ALL_NUMERIC_COLS = RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS
ALL_RAW_FEATURE_COLS = RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create stateless domain-specific credit risk features without data leakage.

    Features added:
    - monthly_payment_estimate: credit_amount / duration_months
    - credit_per_existing_credit: credit_amount / existing_credits
    - age_to_duration_ratio: age_years / (duration_months / 12)
    """
    out = df.copy()
    duration = pd.to_numeric(out["duration_months"], errors="coerce").clip(lower=1)
    credit_amt = pd.to_numeric(out["credit_amount"], errors="coerce").clip(lower=0)
    existing = pd.to_numeric(out["existing_credits"], errors="coerce").clip(lower=1)
    age = pd.to_numeric(out["age_years"], errors="coerce").clip(lower=18)

    out["monthly_payment_estimate"] = credit_amt / duration
    out["credit_per_existing_credit"] = credit_amt / existing
    out["age_to_duration_ratio"] = age / (duration / 12.0).clip(lower=0.1)
    return out


def load_and_split_data(
    data_path: Path = DATA_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load dataset, map target to binary (0=Good, 1=Bad), and perform stratified split."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataset.")

    y = df[TARGET_COL].map(TARGET_MAPPING)
    if y.isna().any():
        unmapped = df.loc[y.isna(), TARGET_COL].unique().tolist()
        raise ValueError(f"Unmapped target values found: {unmapped}")

    X = df.drop(columns=[TARGET_COL])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y.astype(int),
        test_size=test_size,
        random_state=random_state,
        stratify=y.astype(int),
    )

    logger.info(
        "Split data: train=%d (Bad=%.1f%%), test=%d (Bad=%.1f%%)",
        len(X_train),
        y_train.mean() * 100,
        len(X_test),
        y_test.mean() * 100,
    )
    return X_train, X_test, y_train, y_test


def build_column_transformer() -> ColumnTransformer:
    """Build the ColumnTransformer for numerical scaling and categorical encoding."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, ALL_NUMERIC_COLS),
            ("cat", categorical_pipeline, RAW_CATEGORICAL_COLS),
        ],
        remainder="drop",
    )


def build_preprocessor() -> Pipeline:
    """Build a scikit-learn preprocessing pipeline with feature engineering,
    imputation, scaling, and one-hot encoding."""
    return Pipeline(
        steps=[
            ("feature_engineering", FunctionTransformer(add_domain_features, validate=False)),
            ("column_transformer", build_column_transformer()),
        ]
    )


def build_training_pipeline(
    estimator,
    use_smote: bool = False,
    random_state: int = RANDOM_STATE,
):
    """Wrap feature engineering, column transformation, optional in-fold SMOTE, and estimator."""
    steps = [
        ("feature_engineering", FunctionTransformer(add_domain_features, validate=False)),
        ("column_transformer", build_column_transformer()),
    ]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=random_state)))
        steps.append(("model", estimator))
        return ImbPipeline(steps=steps)
    steps.append(("model", estimator))
    return Pipeline(steps=steps)


def get_feature_names(fitted_preprocessor: Pipeline) -> list[str]:
    """Extract output feature names from a fitted preprocessing pipeline."""
    ct: ColumnTransformer = fitted_preprocessor.named_steps["column_transformer"]
    cat_encoder: OneHotEncoder = ct.named_transformers_["cat"].named_steps["encoder"]
    cat_names = cat_encoder.get_feature_names_out(RAW_CATEGORICAL_COLS).tolist()
    return ALL_NUMERIC_COLS + cat_names


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    X_train, X_test, y_train, y_test = load_and_split_data()
    prep = build_preprocessor()
    X_train_proc = prep.fit_transform(X_train)
    X_test_proc = prep.transform(X_test)
    feat_names = get_feature_names(prep)
    print(f"X_train_proc shape: {X_train_proc.shape}")
    print(f"X_test_proc shape:  {X_test_proc.shape}")
    print(f"Total engineered+encoded features: {len(feat_names)}")
    print(f"Any NaNs in train/test: {np.isnan(X_train_proc).any()} / {np.isnan(X_test_proc).any()}")
