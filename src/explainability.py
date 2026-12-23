"""Phase 5: Explainable AI (SHAP global & local explanations + feature importance)."""

import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import (
    CATEGORY_LABELS,
    FEATURE_DISPLAY_NAMES,
    FIGURES_DIR,
    MODELS_DIR,
    REPORTS_DIR,
)
from src.preprocessing import ALL_NUMERIC_COLS, RAW_CATEGORICAL_COLS, load_and_split_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def format_encoded_feature_name(raw_name: str) -> str:
    """Convert transformed feature names (e.g. checking_account_status_A11) to readable labels."""
    if raw_name in FEATURE_DISPLAY_NAMES:
        return FEATURE_DISPLAY_NAMES[raw_name]
    engineered_labels = {
        "monthly_payment_estimate": "Monthly Payment Estimate (DM/mo)",
        "credit_per_existing_credit": "Credit per Existing Credit Line",
        "age_to_duration_ratio": "Age-to-Loan-Duration Ratio",
    }
    if raw_name in engineered_labels:
        return engineered_labels[raw_name]

    for cat_col in sorted(RAW_CATEGORICAL_COLS, key=len, reverse=True):
        prefix = f"{cat_col}_"
        if raw_name.startswith(prefix):
            code = raw_name[len(prefix) :]
            col_label = FEATURE_DISPLAY_NAMES.get(cat_col, cat_col)
            code_label = CATEGORY_LABELS.get(cat_col, {}).get(code, code)
            return f"{col_label}: {code_label}"
    return raw_name


def transform_for_model(pipeline, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Apply the pipeline's feature engineering and column transformer without resampling."""
    X_fe = pipeline.named_steps["feature_engineering"].transform(X)
    ct = pipeline.named_steps["column_transformer"]
    X_proc = ct.transform(X_fe)

    cat_encoder = ct.named_transformers_["cat"].named_steps["encoder"]
    cat_names = cat_encoder.get_feature_names_out(RAW_CATEGORICAL_COLS).tolist()
    raw_names = ALL_NUMERIC_COLS + cat_names
    readable_names = [format_encoded_feature_name(n) for n in raw_names]
    return X_proc, readable_names


def _extract_positive_class_shap(shap_values, expected_value) -> tuple[np.ndarray, float]:
    """Normalize SHAP output across SHAP versions to (n_samples, n_features) for class 1 (Bad)."""
    if isinstance(shap_values, list):
        sv = np.asarray(shap_values[1])
    elif hasattr(shap_values, "values"):
        arr = np.asarray(shap_values.values)
        sv = arr[:, :, 1] if arr.ndim == 3 else arr
    else:
        arr = np.asarray(shap_values)
        sv = arr[:, :, 1] if arr.ndim == 3 else arr

    if isinstance(expected_value, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(expected_value).ravel()
        base = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    else:
        base = float(expected_value)
    return sv, base


def compute_shap_values(pipeline, X: pd.DataFrame) -> dict:
    """Compute SHAP values for the fitted pipeline's estimator on input DataFrame X."""
    X_proc, feature_names = transform_for_model(pipeline, X)
    model = pipeline.named_steps["model"]

    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X_proc)
    sv_pos, base_val = _extract_positive_class_shap(raw_shap, explainer.expected_value)

    return {
        "shap_values": sv_pos,
        "base_value": base_val,
        "X_processed": X_proc,
        "feature_names": feature_names,
    }


def explain_single_prediction(pipeline, X_single: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """Return top contributing features (associated with higher/lower predicted risk) for one row."""
    res = compute_shap_values(pipeline, X_single)
    sv = res["shap_values"][0]
    names = res["feature_names"]

    df_exp = pd.DataFrame(
        {
            "feature": names,
            "shap_value": sv,
            "abs_shap": np.abs(sv),
            "direction": np.where(sv >= 0, "Increases Predicted Risk", "Decreases Predicted Risk"),
        }
    )
    return df_exp.sort_values("abs_shap", ascending=False).head(top_n).reset_index(drop=True)


def generate_global_explainability_artifacts(
    figures_dir: Path = FIGURES_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    """Generate global SHAP summary plot, top feature importance chart, and CSV table."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    pipeline = joblib.load(MODELS_DIR / "best_model.pkl")
    _, X_test, _, _ = load_and_split_data()

    shap_res = compute_shap_values(pipeline, X_test)
    sv = shap_res["shap_values"]
    X_proc = shap_res["X_processed"]
    names = shap_res["feature_names"]
    model = pipeline.named_steps["model"]

    mean_abs_shap = np.mean(np.abs(sv), axis=0)
    mean_signed_shap = np.mean(sv, axis=0)

    df_imp = pd.DataFrame(
        {
            "feature": names,
            "mean_abs_shap": np.round(mean_abs_shap, 5),
            "mean_signed_shap": np.round(mean_signed_shap, 5),
            "model_importance": np.round(
                getattr(model, "feature_importances_", np.zeros(len(names))), 5
            ),
        }
    ).sort_values("mean_abs_shap", ascending=False)

    imp_csv = reports_dir / "global_feature_importance.csv"
    df_imp.to_csv(imp_csv, index=False)
    logger.info("Saved global feature importance CSV to %s", imp_csv)

    # 1. SHAP Beeswarm Summary Plot
    plt.figure(figsize=(10, 7))
    shap.summary_plot(sv, X_proc, feature_names=names, max_display=15, show=False)
    plt.title("SHAP Summary Plot (Impact on Bad Credit Prediction)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p1 = figures_dir / "10_shap_summary.png"
    plt.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Top 15 Global Mean |SHAP| Bar Chart
    top15 = df_imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh(top15["feature"], top15["mean_abs_shap"], color="#2c5282", alpha=0.9)
    ax.set_xlabel("Mean |SHAP Value| (Average Impact on Predicted Risk)")
    ax.set_title("Top 15 Most Influential Features (Global SHAP Importance)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    p2 = figures_dir / "11_global_feature_importance.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info("Saved SHAP explainability charts to %s", figures_dir)
    return {
        "importance_csv": str(imp_csv),
        "shap_summary_plot": str(p1),
        "global_importance_plot": str(p2),
        "top_5_features": df_imp.head(5)["feature"].tolist(),
    }


if __name__ == "__main__":
    out = generate_global_explainability_artifacts()
    print(out)
