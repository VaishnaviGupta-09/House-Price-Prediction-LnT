"""Step 3: Exploratory Data Analysis (EDA).

Generates publication-quality visualizations (histograms, scatter plots,
location/bedroom boxplots, and correlation heatmaps) saved to outputs/figures/
and exports quantitative EDA findings to outputs/eda_summary.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_CSV_PATH = PROJECT_ROOT / "data" / "ames_housing_cleaned.csv"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
EDA_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "eda_summary.json"

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
PALETTE_PRIMARY = "#1f4e79"
PALETTE_ACCENT = "#d95f02"


def _currency_formatter(x: float, _pos: int) -> str:
    if x >= 1000:
        return f"${x / 1000:.0f}k"
    return f"${x:.0f}"


def plot_price_distribution(df: pd.DataFrame) -> Path:
    """Histogram & KDE of SalePrice (raw vs log-transformed)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

    mean_price = df["SalePrice"].mean()
    median_price = df["SalePrice"].median()

    sns.histplot(df["SalePrice"], kde=True, bins=40, color=PALETTE_PRIMARY, ax=axes[0])
    axes[0].axvline(mean_price, color="#c0392b", linestyle="--", linewidth=1.8, label=f"Mean: ${mean_price:,.0f}")
    axes[0].axvline(median_price, color="#27ae60", linestyle="-.", linewidth=1.8, label=f"Median: ${median_price:,.0f}")
    axes[0].xaxis.set_major_formatter(mtick.FuncFormatter(_currency_formatter))
    axes[0].set_title("Distribution of House Sale Prices (Raw)", fontweight="bold")
    axes[0].set_xlabel("Sale Price (USD)")
    axes[0].set_ylabel("Number of Houses")
    axes[0].legend()

    log_prices = np.log1p(df["SalePrice"])
    sns.histplot(log_prices, kde=True, bins=40, color="#2e7d32", ax=axes[1])
    axes[1].set_title("Log-Transformed Sale Price Distribution (log1p)", fontweight="bold")
    axes[1].set_xlabel("log(1 + SalePrice)")
    axes[1].set_ylabel("Number of Houses")

    plt.suptitle("Target Variable Analysis: SalePrice Distribution", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = FIGURES_DIR / "01_price_distribution.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_feature_histograms(df: pd.DataFrame) -> Path:
    """2x2 grid of histograms for core structural & numeric features."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=300)

    sns.histplot(df["GrLivArea"], kde=True, bins=35, color="#1f4e79", ax=axes[0, 0])
    axes[0, 0].set_title("Above-Grade Living Area (Sq Ft)", fontweight="bold")
    axes[0, 0].set_xlabel("GrLivArea (Sq Ft)")
    axes[0, 0].set_ylabel("Count")

    bedroom_counts = df["BedroomAbvGr"].value_counts().sort_index()
    sns.barplot(x=bedroom_counts.index, y=bedroom_counts.values, color="#2b7bba", ax=axes[0, 1])
    axes[0, 1].set_title("Distribution of Bedrooms Above Grade", fontweight="bold")
    axes[0, 1].set_xlabel("Number of Bedrooms (BedroomAbvGr)")
    axes[0, 1].set_ylabel("Count")

    qual_counts = df["OverallQual"].value_counts().sort_index()
    sns.barplot(x=qual_counts.index, y=qual_counts.values, color="#3b8ea5", ax=axes[1, 0])
    axes[1, 0].set_title("Overall Material & Finish Quality (1-10)", fontweight="bold")
    axes[1, 0].set_xlabel("OverallQual Rating")
    axes[1, 0].set_ylabel("Count")

    sns.histplot(df["YearBuilt"], kde=True, bins=30, color="#d95f02", ax=axes[1, 1])
    axes[1, 1].set_title("Year Built Distribution", fontweight="bold")
    axes[1, 1].set_xlabel("Year Built")
    axes[1, 1].set_ylabel("Count")

    plt.suptitle("Feature Distributions Across Key Housing Attributes", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_path = FIGURES_DIR / "02_feature_histograms.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_scatter_relationships(df: pd.DataFrame) -> Path:
    """2x2 scatter plots comparing square footage, basement, and age vs SalePrice."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)

    specs = [
        ("GrLivArea", "Living Area (Sq Ft) vs. Sale Price", "OverallQual"),
        ("TotalSF", "Total Square Footage (Living + Basement) vs. Sale Price", "OverallQual"),
        ("TotalBsmtSF", "Total Basement Area (Sq Ft) vs. Sale Price", "BedroomAbvGr"),
        ("YearBuilt", "Year Built vs. Sale Price", "OverallQual"),
    ]

    for ax, (col, title, hue_col) in zip(axes.flat, specs):
        sc = ax.scatter(
            df[col],
            df["SalePrice"],
            c=df[hue_col],
            cmap="viridis",
            alpha=0.65,
            edgecolors="white",
            linewidth=0.4,
            s=36,
        )
        # Add linear regression trend line
        x_vals = df[col].to_numpy(dtype=float)
        y_vals = df["SalePrice"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x_vals, y_vals, 1)
        x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
        ax.plot(x_line, slope * x_line + intercept, color="#c0392b", linewidth=2, linestyle="--", label="Linear Trend")

        corr = np.corrcoef(x_vals, y_vals)[0, 1]
        ax.set_title(f"{title} (r = {corr:.2f})", fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Sale Price (USD)")
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(_currency_formatter))
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label(hue_col)
        ax.legend(loc="upper left")

    plt.suptitle("Scatter Plot Relationships: Key Features vs. House Sale Price", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_path = FIGURES_DIR / "03_scatter_relationships.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_location_and_bedrooms(df: pd.DataFrame) -> Path:
    """Boxplots of SalePrice by Neighborhood (Location) and Bedrooms."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.5), dpi=300, gridspec_kw={"width_ratios": [1.45, 1]})

    order = (
        df.groupby("Neighborhood")["SalePrice"]
        .median()
        .sort_values(ascending=True)
        .index.tolist()
    )
    sns.boxplot(
        data=df,
        y="Neighborhood",
        x="SalePrice",
        order=order,
        color="#4a90d9",
        fliersize=2.5,
        ax=axes[0],
    )
    axes[0].xaxis.set_major_formatter(mtick.FuncFormatter(_currency_formatter))
    axes[0].set_title("Sale Price Distribution by Neighborhood (Location)", fontweight="bold")
    axes[0].set_xlabel("Sale Price (USD)")
    axes[0].set_ylabel("Neighborhood")

    sns.boxplot(
        data=df,
        x="BedroomAbvGr",
        y="SalePrice",
        color="#66b2a3",
        fliersize=3,
        ax=axes[1],
    )
    axes[1].yaxis.set_major_formatter(mtick.FuncFormatter(_currency_formatter))
    axes[1].set_title("Sale Price by Number of Bedrooms", fontweight="bold")
    axes[1].set_xlabel("Bedrooms Above Grade (BedroomAbvGr)")
    axes[1].set_ylabel("Sale Price (USD)")

    plt.suptitle("Location and Bedroom Count Impact on House Prices", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_path = FIGURES_DIR / "04_location_and_bedrooms.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(df: pd.DataFrame) -> tuple[Path, list[dict[str, Any]]]:
    """Annotated correlation heatmap of top numerical features correlated with SalePrice."""
    numeric_df = df.select_dtypes(include=["number"])
    corrs = numeric_df.corr()["SalePrice"].dropna().sort_values(ascending=False)
    top_cols = corrs.head(14).index.tolist()

    corr_matrix = numeric_df[top_cols].corr()
    fig, ax = plt.subplots(figsize=(12, 9.5), dpi=300)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.5,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap: Top Numerical Features Correlated with SalePrice", fontsize=12.5, fontweight="bold", pad=12)
    plt.tight_layout()
    out_path = FIGURES_DIR / "05_correlation_heatmap.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)

    top_corr_list = [
        {"feature": str(feat), "pearson_r": round(float(val), 4)}
        for feat, val in corrs.drop("SalePrice", errors="ignore").head(12).items()
    ]
    return out_path, top_corr_list


def run_eda() -> dict[str, Any]:
    """Execute full EDA workflow and save charts + quantitative summary."""
    if not CLEAN_CSV_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset not found at {CLEAN_CSV_PATH}. Run preprocess.py first.")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CLEAN_CSV_PATH)

    p1 = plot_price_distribution(df)
    p2 = plot_feature_histograms(df)
    p3 = plot_scatter_relationships(df)
    p4 = plot_location_and_bedrooms(df)
    p5, top_corrs = plot_correlation_heatmap(df)

    neigh_stats = (
        df.groupby("Neighborhood")["SalePrice"]
        .agg(["count", "median", "mean"])
        .sort_values("median", ascending=False)
    )
    top_neighborhoods = [
        {
            "neighborhood": str(idx),
            "count": int(row["count"]),
            "median_price": round(float(row["median"]), 2),
            "mean_price": round(float(row["mean"]), 2),
        }
        for idx, row in neigh_stats.head(5).iterrows()
    ]
    bottom_neighborhoods = [
        {
            "neighborhood": str(idx),
            "count": int(row["count"]),
            "median_price": round(float(row["median"]), 2),
            "mean_price": round(float(row["mean"]), 2),
        }
        for idx, row in neigh_stats.tail(5).iterrows()
    ]

    summary = {
        "rows_analyzed": int(len(df)),
        "figures": [
            str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
            for p in (p1, p2, p3, p4, p5)
        ],
        "top_correlations_with_sale_price": top_corrs,
        "top_5_neighborhoods": top_neighborhoods,
        "bottom_5_neighborhoods": bottom_neighborhoods,
        "key_feature_stats": {
            col: {
                "mean": round(float(df[col].mean()), 2),
                "median": round(float(df[col].median()), 2),
                "min": round(float(df[col].min()), 2),
                "max": round(float(df[col].max()), 2),
            }
            for col in ["SalePrice", "GrLivArea", "TotalSF", "TotalBsmtSF", "BedroomAbvGr", "OverallQual", "YearBuilt"]
            if col in df.columns
        },
    }

    EDA_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    eda_res = run_eda()
    print("Generated EDA figures:")
    for fig_path in eda_res["figures"]:
        print(f"  - {fig_path}")
