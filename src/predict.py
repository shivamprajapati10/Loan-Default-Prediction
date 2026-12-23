"""Phase 6: Reusable prediction, input validation, and artifact loading module."""

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import CATEGORY_LABELS, MODELS_DIR
from src.explainability import explain_single_prediction
from src.preprocessing import ALL_RAW_FEATURE_COLS, RAW_CATEGORICAL_COLS, RAW_NUMERIC_COLS

logger = logging.getLogger(__name__)

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "duration_months": (1, 120),
    "credit_amount": (100, 100000),
    "installment_rate_percent": (1, 10),
    "residence_since": (1, 20),
    "age_years": (18, 100),
    "existing_credits": (1, 20),
    "dependents": (1, 10),
}


def load_artifacts(
    models_dir: Path = MODELS_DIR,
) -> tuple[Any, dict]:
    """Load saved end-to-end model pipeline and metadata independently."""
    model_path = models_dir / "best_model.pkl"
    meta_path = models_dir / "model_metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found at {model_path}. Run src/train.py first.")
    if not meta_path.exists():
        raise FileNotFoundError(f"Model metadata not found at {meta_path}. Run src/train.py first.")

    pipeline = joblib.load(model_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return pipeline, metadata


def validate_applicant_input(applicant_data: dict[str, Any]) -> pd.DataFrame:
    """Validate applicant dictionary and return a single-row DataFrame in training column order."""
    missing = [col for col in ALL_RAW_FEATURE_COLS if col not in applicant_data]
    if missing:
        raise ValueError(f"Missing required applicant fields: {missing}")

    cleaned: dict[str, Any] = {}
    for col in RAW_NUMERIC_COLS:
        val = applicant_data[col]
        try:
            num_val = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{col}' must be numeric, got {val!r}.") from exc

        low, high = NUMERIC_BOUNDS[col]
        if not (low <= num_val <= high):
            raise ValueError(f"Field '{col}' must be between {low} and {high}, got {num_val}.")
        cleaned[col] = num_val

    for col in RAW_CATEGORICAL_COLS:
        val = str(applicant_data[col]).strip()
        valid_codes = CATEGORY_LABELS.get(col, {})
        if valid_codes and val not in valid_codes:
            raise ValueError(
                f"Invalid code {val!r} for '{col}'. Expected one of {list(valid_codes.keys())}."
            )
        cleaned[col] = val

    return pd.DataFrame([cleaned], columns=ALL_RAW_FEATURE_COLS)


def classify_risk_tier(bad_score: float, threshold: float) -> str:
    """Assign an educational risk tier based on model score and decision threshold."""
    if bad_score < threshold:
        return "Low Risk (Below Threshold)"
    if bad_score < max(threshold + 0.25, 0.55):
        return "Moderate Risk (Review Recommended)"
    return "High Risk (Elevated Default Signal)"


def predict_applicant(
    applicant_data: dict[str, Any],
    pipeline: Any | None = None,
    metadata: dict | None = None,
    threshold: float | None = None,
    include_explanation: bool = True,
) -> dict[str, Any]:
    """Validate input, predict credit risk score & category, and explain key drivers."""
    if pipeline is None or metadata is None:
        pipeline, metadata = load_artifacts()

    input_df = validate_applicant_input(applicant_data)
    used_threshold = (
        float(threshold)
        if threshold is not None
        else float(metadata.get("optimal_cost_threshold", 0.50))
    )

    probs = pipeline.predict_proba(input_df)[0]
    classes = list(pipeline.classes_)
    prob_map = dict(zip(classes, probs))

    bad_score = float(prob_map.get(1, 0.0))
    good_score = float(prob_map.get(0, 0.0))
    pred_class = int(bad_score >= used_threshold)
    pred_label = "Bad Credit" if pred_class == 1 else "Good Credit"

    result: dict[str, Any] = {
        "predicted_class": pred_class,
        "predicted_label": pred_label,
        "risk_tier": classify_risk_tier(bad_score, used_threshold),
        "bad_credit_score": round(bad_score, 4),
        "good_credit_score": round(good_score, 4),
        "threshold_used": used_threshold,
        "model_name": metadata.get("selected_model", "Unknown"),
    }

    if include_explanation:
        exp_df = explain_single_prediction(pipeline, input_df, top_n=8)
        result["top_drivers"] = exp_df.to_dict(orient="records")

    return result


if __name__ == "__main__":
    from src.preprocessing import load_and_split_data

    _, X_test, _, y_test = load_and_split_data()
    sample = X_test.iloc[0].to_dict()
    output = predict_applicant(sample)
    print(f"Actual label: {'Bad Credit' if y_test.iloc[0] == 1 else 'Good Credit'}")
    print(json.dumps(output, indent=2))
