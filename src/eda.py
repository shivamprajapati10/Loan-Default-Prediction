"""Phase 1: Data Quality Audit and Exploratory Data Analysis (EDA)."""

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    CATEGORY_LABELS,
    DATA_PATH,
    FEATURE_DISPLAY_NAMES,
    FIGURES_DIR,
    REPORTS_DIR,
    TARGET_COL,
    TARGET_MAPPING,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Consistent, clean visual style
sns.set_theme(style="whitegrid", context="notebook")
GOOD_COLOR = "#1f7a5a"
BAD_COLOR = "#c0392b"
ACCENT_COLOR = "#2c5282"


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw dataset and validate its presence."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)
    logger.info("Loaded dataset from %s with shape %s", path, df.shape)
    return df


def compute_iqr_outliers(df: pd.DataFrame, numeric_cols: list[str]) -> dict:
    """Compute IQR outlier counts and bounds for each numerical column."""
    outliers = {}
    for col in numeric_cols:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((df[col] < lower) | (df[col] > upper)).sum())
        outliers[col] = {
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr": round(iqr, 2),
            "lower_bound": round(lower, 2),
            "upper_bound": round(upper, 2),
            "outlier_count": count,
            "outlier_pct": round(count / len(df) * 100, 2),
        }
    return outliers


def audit_data(df: pd.DataFrame) -> dict:
    """Run data overview, data quality, and imbalance checks."""
    feature_cols = [c for c in df.columns if c != TARGET_COL]
    numeric_cols = df[feature_cols].select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    target_counts = df[TARGET_COL].value_counts().to_dict()
    target_pct = (df[TARGET_COL].value_counts(normalize=True) * 100).round(2).to_dict()

    # Check for unexpected category codes compared to UCI German Credit dictionary
    unexpected_categories = {}
    for col in categorical_cols:
        known_codes = set(CATEGORY_LABELS.get(col, {}).keys())
        observed_codes = set(df[col].dropna().unique())
        unknown = sorted(observed_codes - known_codes)
        if unknown:
            unexpected_categories[col] = unknown

    # Check for non-positive values in strictly positive numeric fields
    invalid_numeric = {
        col: int((df[col] <= 0).sum())
        for col in numeric_cols
        if (df[col] <= 0).any()
    }

    df_num = df.copy()
    df_num["target_binary"] = df_num[TARGET_COL].map(TARGET_MAPPING)

    default_rates = {}
    for col in [
        "checking_account_status",
        "credit_history",
        "savings_account_bonds",
        "employment_since",
        "purpose",
        "housing",
    ]:
        grouped = (
            df_num.groupby(col)["target_binary"]
            .agg(["count", "mean"])
            .sort_values("mean", ascending=False)
        )
        labels_map = CATEGORY_LABELS.get(col, {})
        default_rates[col] = [
            {
                "code": idx,
                "label": labels_map.get(idx, idx),
                "count": int(row["count"]),
                "default_rate_pct": round(float(row["mean"]) * 100, 2),
            }
            for idx, row in grouped.iterrows()
        ]

    group_numeric_summary = (
        df.groupby(TARGET_COL)[numeric_cols]
        .agg(["mean", "median"])
        .round(2)
        .to_dict()
    )

    summary = {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "target_column": TARGET_COL,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "missing_values_total": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "unexpected_categories": unexpected_categories,
        "invalid_non_positive_numeric": invalid_numeric,
        "target_distribution": target_counts,
        "target_distribution_pct": target_pct,
        "imbalance_ratio_good_to_bad": round(
            target_counts.get("Good", 0) / max(target_counts.get("Bad", 1), 1), 2
        ),
        "iqr_outliers": compute_iqr_outliers(df, numeric_cols),
        "default_rates_by_category": default_rates,
        "numeric_summary_by_risk": {
            f"{col}_{stat}": {k: float(v) for k, v in vals.items()}
            for (col, stat), vals in group_numeric_summary.items()
        },
    }
    return summary


def generate_eda_charts(df: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> list[Path]:
    """Generate and save all Phase 1 EDA plots."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    df_plot = df.copy()
    df_plot["target_binary"] = df_plot[TARGET_COL].map(TARGET_MAPPING)

    # 1. Target Distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    counts = df_plot[TARGET_COL].value_counts().reindex(["Good", "Bad"])
    bars = ax.bar(
        ["Good Credit (0)", "Bad Credit / Default (1)"],
        counts.values,
        color=[GOOD_COLOR, BAD_COLOR],
        width=0.55,
        edgecolor="white",
    )
    for bar, count in zip(bars, counts.values):
        pct = count / len(df_plot) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 12,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_title("Target Class Distribution (Credit Risk)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Applicants")
    ax.set_ylim(0, max(counts.values) * 1.15)
    plt.tight_layout()
    p1 = figures_dir / "01_target_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Numerical Feature Distributions
    num_cols = [
        "duration_months",
        "credit_amount",
        "age_years",
        "installment_rate_percent",
        "residence_since",
        "existing_credits",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, col in zip(axes.flat, num_cols):
        sns.histplot(
            data=df_plot,
            x=col,
            hue=TARGET_COL,
            hue_order=["Good", "Bad"],
            palette={"Good": GOOD_COLOR, "Bad": BAD_COLOR},
            kde=True,
            bins=25 if df_plot[col].nunique() > 10 else "auto",
            alpha=0.45,
            ax=ax,
        )
        ax.set_title(FEATURE_DISPLAY_NAMES.get(col, col), fontsize=11, fontweight="bold")
        ax.set_xlabel("")
    fig.suptitle("Numerical Feature Distributions by Credit Risk", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    p2 = figures_dir / "02_numerical_distributions.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Boxplots for Outlier & Spread Inspection
    key_num = ["credit_amount", "duration_months", "age_years"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, col in zip(axes, key_num):
        sns.boxplot(
            data=df_plot,
            x=TARGET_COL,
            y=col,
            hue=TARGET_COL,
            order=["Good", "Bad"],
            palette={"Good": GOOD_COLOR, "Bad": BAD_COLOR},
            legend=False,
            ax=ax,
        )
        ax.set_title(FEATURE_DISPLAY_NAMES.get(col, col), fontsize=11, fontweight="bold")
        ax.set_xlabel("Credit Risk")
        ax.set_ylabel("")
    fig.suptitle("Key Numerical Features: Spread & Outliers by Credit Risk", fontsize=13, fontweight="bold")
    plt.tight_layout()
    p3 = figures_dir / "03_numerical_boxplots_by_risk.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Correlation Heatmap
    corr_cols = df_plot.select_dtypes(include=["number"]).columns.tolist()
    corr_matrix = df_plot[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Matrix (Numerical Features & Binary Target)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    p4 = figures_dir / "04_correlation_heatmap.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Default Rate by Key Categorical Features
    cat_cols = [
        "checking_account_status",
        "credit_history",
        "savings_account_bonds",
        "housing",
        "employment_since",
        "purpose",
    ]
    fig, axes = plt.subplots(3, 2, figsize=(16, 13))
    overall_rate = df_plot["target_binary"].mean() * 100

    for ax, col in zip(axes.flat, cat_cols):
        grouped = (
            df_plot.groupby(col)["target_binary"]
            .agg(["count", "mean"])
            .sort_values("mean", ascending=True)
        )
        labels_map = CATEGORY_LABELS.get(col, {})
        y_labels = [f"{labels_map.get(idx, idx)} (n={int(r['count'])})" for idx, r in grouped.iterrows()]
        rates = grouped["mean"].values * 100

        ax.barh(y_labels, rates, color=ACCENT_COLOR, alpha=0.85)
        ax.axvline(overall_rate, color=BAD_COLOR, linestyle="--", linewidth=1.2, label=f"Overall ({overall_rate:.1f}%)")
        for i, val in enumerate(rates):
            ax.text(val + 0.8, i, f"{val:.1f}%", va="center", fontsize=9)
        ax.set_title(f"Bad Credit Rate by {FEATURE_DISPLAY_NAMES.get(col, col)}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Bad Credit Rate (%)")
        ax.set_xlim(0, max(rates) * 1.2)
        ax.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    p5 = figures_dir / "05_default_rate_by_categories.png"
    fig.savefig(p5, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(p5)

    logger.info("Saved %d EDA charts to %s", len(saved_paths), figures_dir)
    return saved_paths


def run_eda() -> dict:
    """Execute full Phase 1 EDA pipeline and save summary reports."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    summary = audit_data(df)
    charts = generate_eda_charts(df)
    summary["generated_charts"] = [str(p.relative_to(REPORTS_DIR.parent)) for p in charts]

    summary_path = REPORTS_DIR / "eda_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved EDA summary JSON to %s", summary_path)
    return summary


if __name__ == "__main__":
    result = run_eda()
    print(json.dumps(result, indent=2))
