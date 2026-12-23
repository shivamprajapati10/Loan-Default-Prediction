"""Phase 7: Credit Risk Assessment System - Interactive Streamlit Dashboard."""

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    CATEGORY_LABELS,
    DATA_PATH,
    FEATURE_DISPLAY_NAMES,
    FIGURES_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    TARGET_COL,
    TARGET_MAPPING,
)
from src.predict import load_artifacts, predict_applicant
from src.preprocessing import RAW_CATEGORICAL_COLS, RAW_NUMERIC_COLS

st.set_page_config(
    page_title="Credit Risk Assessment System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle financial analytics styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.6rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model_and_metadata():
    return load_artifacts(MODELS_DIR)


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data
def get_reports() -> dict:
    comp = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    thr = pd.read_csv(REPORTS_DIR / "threshold_analysis_cv.csv")
    imp = pd.read_csv(REPORTS_DIR / "global_feature_importance.csv")
    with open(REPORTS_DIR / "eda_summary.json", "r", encoding="utf-8") as f:
        eda = json.load(f)
    return {"comparison": comp, "threshold": thr, "importance": imp, "eda": eda}


try:
    pipeline, metadata = get_model_and_metadata()
    df_raw = get_dataset()
    reports = get_reports()
except Exception as exc:
    st.error("Required model, dataset, or report artifacts could not be loaded.")
    st.exception(exc)
    st.stop()


# Sidebar Navigation
st.sidebar.title("Credit Risk System")
st.sidebar.caption("German Credit Portfolio Analytics")
page = st.sidebar.radio(
    "Navigation",
    [
        "Home Dashboard",
        "Applicant Prediction",
        "Model Performance",
        "Data Analysis",
        "Explainable AI",
        "About Project",
    ],
)

st.sidebar.divider()
st.sidebar.markdown(
    f"""
    **Selected Model:** `{metadata['selected_model']}`  
    **CV ROC-AUC:** `{metadata['cv_roc_auc_mean']:.4f}`  
    **Cost-Optimal Threshold:** `{metadata['optimal_cost_threshold']:.2f}`  
    **Dataset Size:** `{metadata['dataset_rows']:,} records`
    """
)
st.sidebar.caption("Educational portfolio project — not a production lending system.")


# ------------------------------------------------------------------
# 1. HOME DASHBOARD
# ------------------------------------------------------------------
if page == "Home Dashboard":
    st.title("Credit Risk Assessment System")
    st.markdown(
        "End-to-end machine learning system for analyzing loan applicant risk patterns, "
        "predicting default risk scores, and explaining model decisions with SHAP."
    )

    m_opt = metadata["test_metrics_at_optimal_threshold"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Dataset Records", f"{metadata['dataset_rows']:,}")
    col2.metric("Selected Model", metadata["selected_model"])
    col3.metric("CV ROC-AUC (5-Fold)", f"{metadata['cv_roc_auc_mean']:.3f}")
    col4.metric("Bad-Credit Recall (@0.30)", f"{m_opt['recall_bad'] * 100:.1f}%")

    st.divider()
    left, right = st.columns([1.2, 1])

    with left:
        st.subheader("System Summary")
        st.markdown(
            f"""
            - **Problem:** Binary credit risk classification (`Good Credit` vs. `Bad Credit` / default) on the UCI German Credit dataset (**70.0% Good / 30.0% Bad**).
            - **Methodology:** Leakage-free `scikit-learn` / `imblearn` pipeline with domain feature engineering, stratified 80/20 split, Stratified 5-Fold CV, and cost-sensitive threshold tuning.
            - **Cost Matrix Awareness:** Under the UCI German Credit cost matrix, missing a default (**False Negative**) costs **5×** more than flagging a good applicant (**False Positive**). Tuning the threshold from `0.50` to `{metadata['optimal_cost_threshold']:.2f}` reduces test-set misclassification cost from **151** to **105**.
            - **Explainability:** Integrated **SHAP TreeExplainer** provides both global feature rankings and applicant-level risk drivers.
            """
        )

    with right:
        st.subheader("Portfolio Risk Distribution")
        counts = df_raw[TARGET_COL].value_counts().reset_index()
        counts.columns = ["Credit Risk", "Count"]
        fig = px.pie(
            counts,
            names="Credit Risk",
            values="Count",
            color="Credit Risk",
            color_discrete_map={"Good": "#1f7a5a", "Bad": "#c0392b"},
            hole=0.45,
        )
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=300)
        st.plotly_chart(fig, width="stretch")


# ------------------------------------------------------------------
# 2. APPLICANT PREDICTION
# ------------------------------------------------------------------
elif page == "Applicant Prediction":
    st.title("Applicant Credit Risk Assessment")
    st.markdown(
        "Enter applicant financial and demographic details to compute an educational "
        "model risk score and inspect the top contributing features."
    )

    threshold_mode = st.radio(
        "Decision Threshold",
        options=[
            f"Cost-Optimal Threshold ({metadata['optimal_cost_threshold']:.2f}) — Recommended for Default Screening",
            "Standard Threshold (0.50)",
        ],
        horizontal=True,
    )
    selected_threshold = (
        float(metadata["optimal_cost_threshold"])
        if "Cost-Optimal" in threshold_mode
        else 0.50
    )

    applicant_input = {}
    with st.form("applicant_form"):
        col1, col2 = st.columns(2)
        all_features = RAW_NUMERIC_COLS + RAW_CATEGORICAL_COLS

        for idx, feat in enumerate(all_features):
            target_col = col1 if idx % 2 == 0 else col2
            display_name = FEATURE_DISPLAY_NAMES.get(feat, feat)

            with target_col:
                if feat in RAW_NUMERIC_COLS:
                    min_v = int(df_raw[feat].min())
                    max_v = int(df_raw[feat].max())
                    med_v = int(df_raw[feat].median())
                    upper = max(max_v, 50000) if feat == "credit_amount" else max(max_v, 84) if feat == "duration_months" else max_v
                    applicant_input[feat] = st.number_input(
                        display_name,
                        min_value=max(1, min_v) if feat != "age_years" else 18,
                        max_value=upper,
                        value=med_v,
                        step=1,
                        key=f"num_{feat}",
                    )
                else:
                    code_map = CATEGORY_LABELS.get(feat, {})
                    codes = sorted(df_raw[feat].dropna().unique().tolist())
                    applicant_input[feat] = st.selectbox(
                        display_name,
                        options=codes,
                        format_func=lambda c, m=code_map: f"{m.get(c, c)} ({c})",
                        key=f"cat_{feat}",
                    )

        submitted = st.form_submit_button("Assess Credit Risk", type="primary", width="stretch")

    if submitted:
        try:
            res = predict_applicant(
                applicant_input,
                pipeline=pipeline,
                metadata=metadata,
                threshold=selected_threshold,
                include_explanation=True,
            )

            st.divider()
            st.subheader("Assessment Result")

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Predicted Category", res["predicted_label"])
            r2.metric("Model Risk Score (Bad)", f"{res['bad_credit_score'] * 100:.1f}%")
            r3.metric("Threshold Applied", f"{res['threshold_used']:.2f}")
            r4.metric("Risk Tier", res["risk_tier"].split(" (")[0])

            if res["predicted_class"] == 1:
                st.error(
                    f"**Elevated Risk Signal:** The model risk score ({res['bad_credit_score']:.2%}) "
                    f"meets or exceeds the decision threshold ({res['threshold_used']:.2f}). "
                    f"Tier: **{res['risk_tier']}**."
                )
            else:
                st.success(
                    f"**Lower Risk Signal:** The model risk score ({res['bad_credit_score']:.2%}) "
                    f"is below the decision threshold ({res['threshold_used']:.2f}). "
                    f"Tier: **{res['risk_tier']}**."
                )

            st.info(
                "**Note on Model Score:** This score is an uncalibrated Random Forest output derived from "
                "historical 1994 German Credit data (with SMOTE training balance). It should be interpreted "
                "as a relative risk indicator, not a guaranteed real-world default probability."
            )

            st.subheader("Top Contributing Features for This Applicant (SHAP)")
            df_exp = pd.DataFrame(res["top_drivers"]).iloc[::-1]
            fig_exp = px.bar(
                df_exp,
                x="shap_value",
                y="feature",
                orientation="h",
                color="direction",
                color_discrete_map={
                    "Increases Predicted Risk": "#c0392b",
                    "Decreases Predicted Risk": "#1f7a5a",
                },
                labels={"shap_value": "SHAP Contribution to Bad-Credit Score", "feature": ""},
            )
            fig_exp.update_layout(height=380, margin=dict(t=10, b=10, l=10, r=10), legend_title="")
            st.plotly_chart(fig_exp, width="stretch")
            st.caption(
                "SHAP values show how each feature pushed this prediction higher or lower relative to the "
                "model's baseline. Feature associations do not imply causal relationships."
            )
        except Exception as exc:
            st.error(f"Input validation or prediction error: {exc}")


# ------------------------------------------------------------------
# 3. MODEL PERFORMANCE
# ------------------------------------------------------------------
elif page == "Model Performance":
    st.title("Model Performance & Evaluation")

    thr_choice = st.radio(
        "Inspect Selected Model Metrics At:",
        ["Cost-Optimal Threshold (0.30)", "Default Threshold (0.50)"],
        horizontal=True,
    )
    m = (
        metadata["test_metrics_at_optimal_threshold"]
        if "0.30" in thr_choice
        else metadata["test_metrics_at_0_50"]
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Accuracy", f"{m['accuracy']:.3f}")
    c2.metric("Precision (Bad)", f"{m['precision_bad']:.3f}")
    c3.metric("Recall (Bad)", f"{m['recall_bad']:.3f}")
    c4.metric("F1 (Bad)", f"{m['f1_bad']:.3f}")
    c5.metric("ROC-AUC", f"{m['roc_auc']:.3f}")
    c6.metric("PR-AUC", f"{m['pr_auc']:.3f}")

    st.caption(
        f"UCI Misclassification Cost on Test Set (n=200): **{m['total_cost']}** "
        f"(FN={m['fn']} × 5 + FP={m['fp']} × 1 = {m['total_cost']}, avg **{m['avg_cost_per_applicant']:.3f}**/applicant)."
    )

    st.subheader("All Tuned Models Comparison")
    df_comp = reports["comparison"].drop(columns=["Best_Params"])
    st.dataframe(df_comp, width="stretch", hide_index=True)

    tab1, tab2, tab3 = st.tabs(["Confusion Matrices", "ROC & PR Curves", "Threshold & Cost Analysis"])
    with tab1:
        st.image(str(FIGURES_DIR / "06_confusion_matrix_comparison.png"), width="stretch")
    with tab2:
        st.image(str(FIGURES_DIR / "07_roc_and_pr_curves.png"), width="stretch")
    with tab3:
        st.image(str(FIGURES_DIR / "08_threshold_cost_analysis.png"), width="stretch")


# ------------------------------------------------------------------
# 4. DATA ANALYSIS
# ------------------------------------------------------------------
elif page == "Data Analysis":
    st.title("Exploratory Data Analysis")
    eda = reports["eda"]

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Rows", f"{eda['shape']['rows']:,}")
    d2.metric("Features", f"{eda['shape']['columns'] - 1}")
    d3.metric("Missing Values", f"{eda['missing_values_total']}")
    d4.metric("Duplicate Rows", f"{eda['duplicate_rows']}")

    st.subheader("Interactive Feature Exploration")
    exp_left, exp_right = st.columns(2)

    with exp_left:
        num_feat = st.selectbox(
            "Select Numerical Feature",
            options=RAW_NUMERIC_COLS,
            format_func=lambda c: FEATURE_DISPLAY_NAMES.get(c, c),
        )
        fig_num = px.histogram(
            df_raw,
            x=num_feat,
            color=TARGET_COL,
            barmode="overlay",
            color_discrete_map={"Good": "#1f7a5a", "Bad": "#c0392b"},
            opacity=0.65,
            title=f"{FEATURE_DISPLAY_NAMES.get(num_feat, num_feat)} Distribution by Credit Risk",
        )
        st.plotly_chart(fig_num, width="stretch")

    with exp_right:
        cat_feat = st.selectbox(
            "Select Categorical Feature",
            options=RAW_CATEGORICAL_COLS,
            format_func=lambda c: FEATURE_DISPLAY_NAMES.get(c, c),
        )
        df_cat = df_raw[[cat_feat, TARGET_COL]].copy()
        df_cat["is_bad"] = df_cat[TARGET_COL].map(TARGET_MAPPING)
        grouped = df_cat.groupby(cat_feat)["is_bad"].agg(["count", "mean"]).reset_index()
        grouped["default_rate_pct"] = (grouped["mean"] * 100).round(2)
        label_map = CATEGORY_LABELS.get(cat_feat, {})
        grouped["label"] = grouped[cat_feat].map(lambda x: label_map.get(x, x))
        grouped = grouped.sort_values("default_rate_pct", ascending=True)

        fig_cat = px.bar(
            grouped,
            x="default_rate_pct",
            y="label",
            orientation="h",
            text="default_rate_pct",
            hover_data=["count"],
            title=f"Bad Credit Rate (%) by {FEATURE_DISPLAY_NAMES.get(cat_feat, cat_feat)}",
            labels={"default_rate_pct": "Bad Credit Rate (%)", "label": ""},
        )
        fig_cat.update_traces(marker_color="#2c5282", texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(fig_cat, width="stretch")

    st.subheader("Numerical Correlation Heatmap")
    df_corr = df_raw[RAW_NUMERIC_COLS].copy()
    df_corr["credit_risk_bad"] = df_raw[TARGET_COL].map(TARGET_MAPPING)
    corr = df_corr.corr().round(2)
    fig_heat = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="RdBu_r",
            zmid=0,
            text=corr.values,
            texttemplate="%{text}",
        )
    )
    fig_heat.update_layout(height=480, margin=dict(t=20, b=20, l=20, r=20))
    st.plotly_chart(fig_heat, width="stretch")


# ------------------------------------------------------------------
# 5. EXPLAINABLE AI
# ------------------------------------------------------------------
elif page == "Explainable AI":
    st.title("Explainable AI (SHAP & Feature Importance)")
    st.markdown(
        "Global explanations show which features have the largest average impact on the "
        "selected model's predictions across the 200-applicant test set."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("SHAP Summary (Beeswarm)")
        st.image(str(FIGURES_DIR / "10_shap_summary.png"), width="stretch")
    with col_b:
        st.subheader("Top 15 Features (Mean |SHAP|)")
        st.image(str(FIGURES_DIR / "11_global_feature_importance.png"), width="stretch")

    st.subheader("Global Feature Importance Table")
    st.dataframe(reports["importance"].head(20), width="stretch", hide_index=True)
    st.caption(
        "Note: SHAP values measure how features contribute to model predictions; "
        "they reflect statistical associations in the data rather than causal proof."
    )


# ------------------------------------------------------------------
# 6. ABOUT PROJECT
# ------------------------------------------------------------------
elif page == "About Project":
    st.title("About This Project")
    st.markdown(
        """
        ### Objective
        Transform a baseline loan-default notebook into an end-to-end, reproducible,
        explainable Credit Risk Assessment System suitable for a Data Science & ML Engineering portfolio.

        ### Dataset
        - **Source:** UCI German Credit Dataset (`1,000` applicants, `20` raw attributes, `700` Good / `300` Bad).
        - **Cost Structure:** The dataset specifies an asymmetric misclassification cost where
          predicting `Good` for a `Bad` applicant (**5 units**) is 5× costlier than predicting
          `Bad` for a `Good` applicant (**1 unit**).

        ### Methodology
        1. **Data Audit & EDA:** Verified zero missing values, zero duplicates, skewness/outliers, and default rates across categories.
        2. **Preprocessing & Feature Engineering:** Stratified 80/20 split, stateless domain ratios (`monthly_payment_estimate`, `credit_per_existing_credit`, `age_to_duration_ratio`), `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` inside a unified pipeline.
        3. **Model Development:** Tuned 7 configurations (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, XGBoost, plus in-fold SMOTE variants) using Stratified 5-Fold CV.
        4. **Evaluation & Thresholding:** Selected `Random Forest (SMOTE)` by CV ROC-AUC (`0.8048`) and tuned the decision threshold on out-of-fold CV probabilities (`0.30`) to minimize expected UCI cost.
        5. **Explainability:** Global and applicant-level explanations via `shap.TreeExplainer`.

        ### Limitations & Disclaimer
        - **Historical Scope:** The UCI German Credit dataset reflects historical data from 1994 and uses Deutsche Mark (`DM`) amounts.
        - **Uncalibrated Scores:** Output scores are uncalibrated model probabilities from a SMOTE-balanced training pipeline and are not calibrated real-world default probabilities.
        - **Educational Use Only:** This application is an educational portfolio project and **must not** be used for real-world lending, underwriting, or automated credit decisions.
        """
    )
