"""Phase 3: Model training, Stratified K-Fold CV, hyperparameter tuning, and selection."""

import json
import logging
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    COST_FN,
    COST_FP,
    CV_FOLDS,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
)
from src.preprocessing import (
    ALL_RAW_FEATURE_COLS,
    build_training_pipeline,
    load_and_split_data,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute classification, ranking, and UCI cost-matrix metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = int(fn * COST_FN + fp * COST_FP)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_bad": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_bad": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_bad": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_cost": total_cost,
        "avg_cost_per_applicant": round(total_cost / len(y_true), 4),
    }


def find_optimal_cost_threshold(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
) -> tuple[float, pd.DataFrame]:
    """Sweep probability thresholds on out-of-fold CV predictions to minimize UCI cost."""
    rows = []
    for thr in np.round(np.arange(0.10, 0.86, 0.05), 2):
        m = compute_metrics(y_true, oof_probs, threshold=float(thr))
        rows.append({"threshold": float(thr), **m})
    df_thr = pd.DataFrame(rows)
    best_idx = df_thr["total_cost"].idxmin()
    best_threshold = float(df_thr.loc[best_idx, "threshold"])
    return best_threshold, df_thr


def get_model_specs() -> list[dict]:
    """Define candidate models and hyperparameter search spaces."""
    return [
        {
            "name": "Logistic Regression",
            "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            "use_smote": False,
            "search_type": "grid",
            "param_grid": {
                "model__C": [0.01, 0.1, 0.5, 1.0, 5.0],
                "model__class_weight": [None, "balanced"],
            },
        },
        {
            "name": "Logistic Regression (SMOTE)",
            "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            "use_smote": True,
            "search_type": "grid",
            "param_grid": {
                "model__C": [0.01, 0.1, 0.5, 1.0, 5.0],
            },
        },
        {
            "name": "Decision Tree",
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "use_smote": False,
            "search_type": "grid",
            "param_grid": {
                "model__max_depth": [3, 4, 5, 6, 8],
                "model__min_samples_leaf": [5, 10, 20],
                "model__class_weight": [None, "balanced"],
            },
        },
        {
            "name": "Random Forest",
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            "use_smote": False,
            "search_type": "random",
            "n_iter": 18,
            "param_grid": {
                "model__n_estimators": [200, 300, 400],
                "model__max_depth": [6, 8, 10, None],
                "model__min_samples_leaf": [2, 5, 10],
                "model__class_weight": [None, "balanced"],
            },
        },
        {
            "name": "Random Forest (SMOTE)",
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            "use_smote": True,
            "search_type": "random",
            "n_iter": 12,
            "param_grid": {
                "model__n_estimators": [200, 300, 400],
                "model__max_depth": [6, 8, 10, None],
                "model__min_samples_leaf": [2, 5, 10],
            },
        },
        {
            "name": "Gradient Boosting",
            "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "use_smote": False,
            "search_type": "random",
            "n_iter": 16,
            "param_grid": {
                "model__n_estimators": [100, 150, 200],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [2, 3, 4],
                "model__subsample": [0.8, 1.0],
            },
        },
        {
            "name": "XGBoost",
            "estimator": XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "use_smote": False,
            "search_type": "random",
            "n_iter": 18,
            "param_grid": {
                "model__n_estimators": [100, 150, 250],
                "model__max_depth": [2, 3, 4, 5],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.7, 0.85, 1.0],
                "model__scale_pos_weight": [1.0, 2.33],
            },
        },
    ]


def train_and_select() -> dict:
    """Train, tune, cross-validate, and select the best credit risk pipeline."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_split_data()
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    comparison_rows = []
    fitted_models = {}

    for spec in get_model_specs():
        name = spec["name"]
        logger.info("Tuning %s ...", name)
        pipeline = build_training_pipeline(
            estimator=spec["estimator"],
            use_smote=spec["use_smote"],
            random_state=RANDOM_STATE,
        )

        if spec["search_type"] == "grid":
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=spec["param_grid"],
                scoring="roc_auc",
                cv=cv,
                n_jobs=-1,
                refit=True,
            )
        else:
            search = RandomizedSearchCV(
                estimator=pipeline,
                param_distributions=spec["param_grid"],
                n_iter=spec.get("n_iter", 15),
                scoring="roc_auc",
                cv=cv,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                refit=True,
            )

        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_

        # Cross-validated ROC-AUC & PR-AUC on best estimator
        cv_roc = cross_val_score(best_pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_pr = cross_val_score(best_pipe, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=-1)

        train_probs = best_pipe.predict_proba(X_train)[:, 1]
        test_probs = best_pipe.predict_proba(X_test)[:, 1]

        train_roc = float(roc_auc_score(y_train, train_probs))
        test_metrics = compute_metrics(y_test.to_numpy(), test_probs, threshold=0.50)

        row = {
            "Model": name,
            "CV_ROC_AUC_Mean": round(float(cv_roc.mean()), 4),
            "CV_ROC_AUC_Std": round(float(cv_roc.std()), 4),
            "CV_PR_AUC_Mean": round(float(cv_pr.mean()), 4),
            "Train_ROC_AUC": round(train_roc, 4),
            "Test_ROC_AUC": test_metrics["roc_auc"],
            "Test_PR_AUC": test_metrics["pr_auc"],
            "Test_Accuracy": test_metrics["accuracy"],
            "Test_Precision_Bad": test_metrics["precision_bad"],
            "Test_Recall_Bad": test_metrics["recall_bad"],
            "Test_F1_Bad": test_metrics["f1_bad"],
            "Test_Cost_at_0.50": test_metrics["total_cost"],
            "Best_Params": json.dumps(search.best_params_),
        }
        comparison_rows.append(row)
        fitted_models[name] = {
            "pipeline": best_pipe,
            "best_params": search.best_params_,
            "cv_roc_auc_mean": row["CV_ROC_AUC_Mean"],
            "cv_roc_auc_std": row["CV_ROC_AUC_Std"],
            "cv_pr_auc_mean": row["CV_PR_AUC_Mean"],
            "test_metrics_050": test_metrics,
        }
        logger.info(
            "%s -> CV ROC-AUC: %.4f ± %.4f | Test ROC-AUC: %.4f | Test PR-AUC: %.4f | Test Recall(Bad): %.4f",
            name,
            row["CV_ROC_AUC_Mean"],
            row["CV_ROC_AUC_Std"],
            row["Test_ROC_AUC"],
            row["Test_PR_AUC"],
            row["Test_Recall_Bad"],
        )

    df_comp = pd.DataFrame(comparison_rows).sort_values(
        by=["CV_ROC_AUC_Mean", "CV_PR_AUC_Mean"], ascending=False
    )
    comp_path = REPORTS_DIR / "model_comparison.csv"
    df_comp.to_csv(comp_path, index=False)
    logger.info("Saved model comparison table to %s", comp_path)

    # Select best model by Stratified CV ROC-AUC (avoiding test-set peeking & accuracy bias)
    best_model_name = str(df_comp.iloc[0]["Model"])
    best_info = fitted_models[best_model_name]
    best_pipeline = best_info["pipeline"]

    # Out-of-fold CV probabilities on X_train for leakage-free threshold tuning
    oof_probs = cross_val_predict(
        best_pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    optimal_threshold, df_threshold = find_optimal_cost_threshold(y_train.to_numpy(), oof_probs)
    df_threshold.to_csv(REPORTS_DIR / "threshold_analysis_cv.csv", index=False)

    # Evaluate selected model on held-out test set at both 0.50 and optimal threshold
    test_probs_best = best_pipeline.predict_proba(X_test)[:, 1]
    test_metrics_opt = compute_metrics(
        y_test.to_numpy(), test_probs_best, threshold=optimal_threshold
    )

    model_path = MODELS_DIR / "best_model.pkl"
    joblib.dump(best_pipeline, model_path)
    logger.info("Saved best pipeline (%s) to %s", best_model_name, model_path)

    metadata = {
        "selected_model": best_model_name,
        "selection_criterion": "Highest Stratified 5-Fold CV ROC-AUC",
        "best_params": best_info["best_params"],
        "cv_roc_auc_mean": best_info["cv_roc_auc_mean"],
        "cv_roc_auc_std": best_info["cv_roc_auc_std"],
        "cv_pr_auc_mean": best_info["cv_pr_auc_mean"],
        "default_threshold": 0.50,
        "optimal_cost_threshold": optimal_threshold,
        "cost_matrix": {"fn_cost": COST_FN, "fp_cost": COST_FP},
        "test_metrics_at_0_50": best_info["test_metrics_050"],
        "test_metrics_at_optimal_threshold": test_metrics_opt,
        "raw_features": ALL_RAW_FEATURE_COLS,
        "dataset_rows": int(len(X_train) + len(X_test)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    meta_path = MODELS_DIR / "model_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved model metadata to %s", meta_path)

    return metadata


if __name__ == "__main__":
    meta = train_and_select()
    print("\n=== SELECTED MODEL SUMMARY ===")
    print(json.dumps(meta, indent=2))
