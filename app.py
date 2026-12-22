
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# -------------------------------
# 1. Page configuration
# -------------------------------
st.set_page_config(
    page_title="Credit Risk Prediction",
    page_icon="💳",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / (
    "credit_risk_loan_default_german_credit (1).csv"
)
MODEL_PATH = BASE_DIR / "models" / "logistic_regression_model.pkl"
PREPROCESSOR_PATH = BASE_DIR / "models" / "preprocessor.pkl"

# -------------------------------
# 2. App heading
# -------------------------------
st.title("💳 Credit Risk & Loan Default Prediction")
st.write(
    "Predict a customer's credit risk using your trained "
    "Logistic Regression model."
)

# -------------------------------
# 3. Check and load files
# -------------------------------
try:
    for path in [DATA_PATH, MODEL_PATH, PREPROCESSOR_PATH]:
        if not path.exists():
            st.error(f"File not found: {path}")
            st.stop()

    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    st.success("Dataset and model files loaded successfully.")

except Exception as e:
    st.error("Unable to load the required files.")
    st.exception(e)
    st.stop()

# -------------------------------
# 4. Prepare input columns
# -------------------------------
if "credit_risk" not in df.columns:
    st.error("The dataset does not contain 'credit_risk'.")
    st.write("Available columns:", df.columns.tolist())
    st.stop()

feature_columns = [
    col for col in df.columns if col != "credit_risk"
]

# Use the same feature columns and order as model training.
st.subheader("Enter Customer Details")

customer_data = {}

# -------------------------------
# 5. Customer input form
# -------------------------------
with st.form("credit_risk_form"):
    st.write("Fill in the customer's information.")

    col1, col2 = st.columns(2)

    for i, feature in enumerate(feature_columns):
        column = col1 if i % 2 == 0 else col2

        with column:
            if pd.api.types.is_numeric_dtype(df[feature]):
                default_value = float(df[feature].median())

                customer_data[feature] = st.number_input(
                    feature.replace("_", " ").title(),
                    value=default_value,
                    key=f"input_{feature}"
                )
            else:
                options = df[feature].dropna().unique().tolist()

                if not options:
                    st.warning(f"No available values for {feature}.")
                    continue

                customer_data[feature] = st.selectbox(
                    feature.replace("_", " ").title(),
                    options=options,
                    key=f"input_{feature}"
                )

    submitted = st.form_submit_button(
        "Predict Credit Risk",
        type="primary",
        use_container_width=True
    )

# -------------------------------
# 6. Make prediction
# -------------------------------
if submitted:
    try:
        input_df = pd.DataFrame(
            [customer_data],
            columns=feature_columns
        )

        processed_input = preprocessor.transform(input_df)
        prediction = int(model.predict(processed_input)[0])
        probabilities = model.predict_proba(processed_input)[0]

        # Find probability by class label rather than assuming order.
        class_probabilities = dict(
            zip(model.classes_, probabilities)
        )

        good_probability = class_probabilities.get(0, 0) * 100
        bad_probability = class_probabilities.get(1, 0) * 100

        st.divider()
        st.subheader("Prediction Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            if prediction == 1:
                st.error("Predicted Category: Bad Credit")
            else:
                st.success("Predicted Category: Good Credit")

        with result_col2:
            st.metric(
                "Bad Credit Probability",
                f"{bad_probability:.2f}%"
            )

        st.write("### Prediction Probabilities")

        st.progress(int(round(good_probability)))
        st.write(f"Good Credit: {good_probability:.2f}%")

        st.progress(int(round(bad_probability)))
        st.write(f"Bad Credit: {bad_probability:.2f}%")

        st.caption(
            "Educational prototype only. Predictions are estimates, "
            "not guarantees of repayment or default."
        )

    except Exception as e:
        st.error("Prediction failed. Check the error below.")
        st.exception(e)
