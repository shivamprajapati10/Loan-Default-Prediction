"""Phase 4: Comprehensive model evaluation, threshold analysis, and reporting."""

import json
import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import CLASS_NAMES, COST_FN, COST_FP, FIGURES_DIR, MODELS_DIR, REPORTS_DIR
from src.preprocessing import load_and_split_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", context="notebook")


def generate_evaluation_charts(
    y_test: np.ndarray,
    y_prob: np.ndarray,
    optimal_threshold: float,
    model_name: str,
    df_comp: pd.DataFrame,
    df_thr: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate confusion matrices, ROC/PR curves, threshold cost plot, and model comparison."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Confusion Matrices: Default (0.50) vs Cost-Optimal Threshold
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, thr, label in [
        (axes[0], 0.50, "Default Threshold (0.50)"),
        (axes[1], optimal_threshold, f"Cost-Optimal Threshold ({optimal_threshold:.2f})"),
    ]:
        y_pred = (y_prob >= thr).astype(int)
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{model_name}\n{label}", fontsize=11, fontweight="bold")
        ax.grid(False)
    plt.tight_layout()
    p1 = figures_dir / "06_confusion_matrix_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. ROC Curve & Precision-Recall Curve
    fpr, tpr, roc_thrs = roc_curve(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)
    precision, recall, pr_thrs = precision_recall_curve(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # ROC
    axes[0].plot(fpr, tpr, color="#2c5282", lw=2.2, label=f"{model_name} (ROC-AUC = {roc_auc:.3f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline (0.500)")
    for thr, marker, color in [(0.50, "o", "#e67e22"), (optimal_threshold, "D", "#c0392b")]:
        idx = int(np.argmin(np.abs(roc_thrs - thr)))
        axes[0].scatter(fpr[idx], tpr[idx], marker=marker, s=75, color=color, zorder=5, label=f"Threshold {thr:.2f}")
    axes[0].set_title("ROC Curve (Test Set)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate (Good flagged as Bad)")
    axes[0].set_ylabel("True Positive Rate / Recall (Bad caught)")
    axes[0].legend(loc="lower right", fontsize=9)

    # PR
    baseline_pr = float(np.mean(y_test))
    axes[1].plot(recall, precision, color="#1f7a5a", lw=2.2, label=f"{model_name} (PR-AUC = {pr_auc:.3f})")
    axes[1].axhline(baseline_pr, linestyle="--", color="gray", label=f"No-Skill Baseline ({baseline_pr:.2f})")
    for thr, marker, color in [(0.50, "o", "#e67e22"), (optimal_threshold, "D", "#c0392b")]:
        idx = int(np.argmin(np.abs(pr_thrs - thr)))
        axes[1].scatter(recall[idx], precision[idx], marker=marker, s=75, color=color, zorder=5, label=f"Threshold {thr:.2f}")
    axes[1].set_title("Precision-Recall Curve (Bad Credit Class)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Recall (Bad Credit)")
    axes[1].set_ylabel("Precision (Bad Credit)")
    axes[1].legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    p2 = figures_dir / "07_roc_and_pr_curves.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Threshold vs UCI Cost & Recall/Precision (Out-of-Fold CV)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(df_thr["threshold"], df_thr["total_cost"], marker="o", color="#c0392b", lw=2)
    axes[0].axvline(optimal_threshold, linestyle="--", color="#2c5282", label=f"Optimal Threshold = {optimal_threshold:.2f}")
    axes[0].axvline(0.50, linestyle=":", color="gray", label="Default Threshold = 0.50")
    axes[0].set_title(f"CV Total Cost vs. Threshold (FN={COST_FN}, FP={COST_FP})", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Decision Threshold")
    axes[0].set_ylabel("Total Misclassification Cost (CV)")
    axes[0].legend()

    axes[1].plot(df_thr["threshold"], df_thr["recall_bad"], marker="o", color="#1f7a5a", lw=2, label="Recall (Bad Credit)")
    axes[1].plot(df_thr["threshold"], df_thr["precision_bad"], marker="s", color="#2c5282", lw=2, label="Precision (Bad Credit)")
    axes[1].plot(df_thr["threshold"], df_thr["f1_bad"], marker="^", color="#8e44ad", lw=1.8, linestyle="--", label="F1-Score (Bad Credit)")
    axes[1].axvline(optimal_threshold, linestyle="--", color="#c0392b", label=f"Optimal = {optimal_threshold:.2f}")
    axes[1].set_title("CV Recall, Precision & F1 vs. Threshold", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Decision Threshold")
    axes[1].set_ylabel("Score")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    p3 = figures_dir / "08_threshold_cost_analysis.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Model Comparison Bar Chart
    df_plot = df_comp.sort_values("CV_ROC_AUC_Mean", ascending=True)
    y_pos = np.arange(len(df_plot))
    height = 0.25

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(y_pos + height, df_plot["CV_ROC_AUC_Mean"], height, label="CV ROC-AUC", color="#2c5282")
    ax.barh(y_pos, df_plot["Test_ROC_AUC"], height, label="Test ROC-AUC", color="#3182ce")
    ax.barh(y_pos - height, df_plot["Test_PR_AUC"], height, label="Test PR-AUC", color="#1f7a5a")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["Model"])
    ax.set_xlim(0.4, 0.92)
    ax.set_xlabel("Score")
    ax.set_title("Model Comparison: Stratified CV ROC-AUC, Test ROC-AUC & Test PR-AUC", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    p4 = figures_dir / "09_model_comparison_chart.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    logger.info("Saved %d evaluation charts to %s", len(saved), figures_dir)
    return saved


def run_evaluation() -> Path:
    """Load saved model & metadata, generate evaluation charts, and write evaluation_report.txt."""
    model_path = MODELS_DIR / "best_model.pkl"
    meta_path = MODELS_DIR / "model_metadata.json"
    comp_path = REPORTS_DIR / "model_comparison.csv"
    thr_path = REPORTS_DIR / "threshold_analysis_cv.csv"

    pipeline = joblib.load(model_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    df_comp = pd.read_csv(comp_path)
    df_thr = pd.read_csv(thr_path)

    _, X_test, _, y_test = load_and_split_data()
    y_test_arr = y_test.to_numpy()
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    opt_thr = float(metadata["optimal_cost_threshold"])
    model_name = metadata["selected_model"]

    generate_evaluation_charts(
        y_test=y_test_arr,
        y_prob=y_prob,
        optimal_threshold=opt_thr,
        model_name=model_name,
        df_comp=df_comp,
        df_thr=df_thr,
    )

    y_pred_050 = (y_prob >= 0.50).astype(int)
    y_pred_opt = (y_prob >= opt_thr).astype(int)

    rep_050 = classification_report(y_test_arr, y_pred_050, target_names=CLASS_NAMES, digits=4)
    rep_opt = classification_report(y_test_arr, y_pred_opt, target_names=CLASS_NAMES, digits=4)
    cm_050 = confusion_matrix(y_test_arr, y_pred_050)
    cm_opt = confusion_matrix(y_test_arr, y_pred_opt)

    report_lines = [
        "======================================================================",
        "CREDIT RISK ASSESSMENT SYSTEM - PHASE 4 EVALUATION REPORT",
        "======================================================================",
        f"Selected Model      : {model_name}",
        f"Selection Criterion : {metadata['selection_criterion']}",
        f"Best Hyperparameters: {json.dumps(metadata['best_params'])}",
        f"Stratified 5-Fold CV: ROC-AUC = {metadata['cv_roc_auc_mean']:.4f} +/- {metadata['cv_roc_auc_std']:.4f} | PR-AUC = {metadata['cv_pr_auc_mean']:.4f}",
        "",
        "--- MODEL COMPARISON TABLE ---",
        df_comp.drop(columns=["Best_Params"]).to_string(index=False),
        "",
        "--- CREDIT RISK ERROR INTERPRETATION & UCI COST MATRIX ---",
        f"UCI German Credit Cost Matrix: False Negative (FN) = {COST_FN}, False Positive (FP) = {COST_FP}",
        "- False Negative (Actual Bad predicted as Good): Approving a high-risk borrower who defaults.",
        "  This causes direct principal/interest loss (5x cost in the UCI matrix).",
        "- False Positive (Actual Good predicted as Bad): Declining or flagging a creditworthy applicant.",
        "  This causes missed lending revenue/opportunity cost (1x cost in the UCI matrix).",
        "- Note: High accuracy alone does NOT guarantee a reliable lending model, especially under",
        "  70/30 class imbalance where missing defaults carries 5x higher financial cost.",
        "",
        f"--- TEST SET PERFORMANCE AT DEFAULT THRESHOLD (0.50) ---",
        f"Confusion Matrix [[TN, FP], [FN, TP]]: {cm_050.tolist()}",
        f"Total UCI Cost: {metadata['test_metrics_at_0_50']['total_cost']} "
        f"(Avg {metadata['test_metrics_at_0_50']['avg_cost_per_applicant']:.3f}/applicant)",
        rep_050,
        f"--- TEST SET PERFORMANCE AT COST-OPTIMAL THRESHOLD ({opt_thr:.2f}) ---",
        f"Confusion Matrix [[TN, FP], [FN, TP]]: {cm_opt.tolist()}",
        f"Total UCI Cost: {metadata['test_metrics_at_optimal_threshold']['total_cost']} "
        f"(Avg {metadata['test_metrics_at_optimal_threshold']['avg_cost_per_applicant']:.3f}/applicant)",
        rep_opt,
    ]

    report_path = REPORTS_DIR / "evaluation_report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    logger.info("Saved evaluation report to %s", report_path)
    return report_path


if __name__ == "__main__":
    path = run_evaluation()
    print(path.read_text(encoding="utf-8"))
