"""Steps 4 & 5: Decision Tree Model Building, Hyperparameter Tuning, and Evaluation.

Trains a baseline (unconstrained) DecisionTreeRegressor and a cross-validated
hyperparameter-tuned DecisionTreeRegressor inside a full preprocessing pipeline.
Computes R^2, MSE, RMSE, MAE, and MAPE across Train, 5-Fold CV, and Test splits,
generates diagnostic visualizations, and persists the deployable pipeline and metadata.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, ParameterGrid, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor, plot_tree

from src.preprocess import (
    FeatureEngineer,
    ORDINAL_FEATURE_CATEGORIES,
    build_preprocessor,
    clean_raw_housing_data,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV_PATH = PROJECT_ROOT / "data" / "ames_housing.csv"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

MODEL_PATH = MODELS_DIR / "house_price_pipeline.joblib"
LEAF_STATS_PATH = MODELS_DIR / "leaf_stats.json"
FEATURE_METADATA_PATH = MODELS_DIR / "feature_metadata.json"
METRICS_PATH = OUTPUTS_DIR / "metrics.json"

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)


def _currency_formatter(x: float, _pos: int) -> str:
    if abs(x) >= 1000:
        return f"${x / 1000:.0f}k"
    return f"${x:.0f}"


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression metrics: R^2, MSE, RMSE, MAE, MAPE."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mse": round(mse, 2),
        "rmse": round(float(np.sqrt(mse)), 2),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "mape_pct": round(float(mean_absolute_percentage_error(y_true, y_pred) * 100), 2),
    }


def _make_pipeline(X_sample: pd.DataFrame, **tree_kwargs: Any) -> Pipeline:
    preprocessor, _ = build_preprocessor(X_sample)
    return Pipeline(
        steps=[
            ("engineer", FeatureEngineer()),
            ("preprocessor", preprocessor),
            ("regressor", DecisionTreeRegressor(random_state=42, **tree_kwargs)),
        ]
    )


def prepare_cv_folds(
    X_train: pd.DataFrame, y_train: pd.Series, cv: KFold
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute leak-free preprocessed train/validation arrays per CV fold."""
    folds = []
    engineer = FeatureEngineer()
    for tr_idx, va_idx in cv.split(X_train, y_train):
        X_tr_raw = X_train.iloc[tr_idx]
        X_va_raw = X_train.iloc[va_idx]
        y_tr = y_train.iloc[tr_idx].to_numpy(dtype=float)
        y_va = y_train.iloc[va_idx].to_numpy(dtype=float)

        preprocessor, _ = build_preprocessor(X_tr_raw)
        X_tr_enc = preprocessor.fit_transform(engineer.transform(X_tr_raw))
        X_va_enc = preprocessor.transform(engineer.transform(X_va_raw))
        folds.append((X_tr_enc, y_tr, X_va_enc, y_va))
    return folds


def _cv_r2_scores_on_folds(
    folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    **tree_kwargs: Any,
) -> list[float]:
    scores = []
    for X_tr_enc, y_tr, X_va_enc, y_va in folds:
        reg = DecisionTreeRegressor(random_state=42, **tree_kwargs)
        reg.fit(X_tr_enc, y_tr)
        scores.append(float(r2_score(y_va, reg.predict(X_va_enc))))
    return scores


def plot_depth_tuning_and_comparison(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    baseline_metrics: dict[str, dict[str, float]],
    tuned_metrics: dict[str, dict[str, float]],
    best_depth: int | None,
) -> Path:
    """Plot Train vs 5-Fold CV R^2 by max_depth alongside Baseline vs Tuned Test scores."""
    depths = list(range(2, 21))
    train_r2_curve = []
    cv_r2_curve = []

    full_preproc, _ = build_preprocessor(X_train)
    X_train_enc = full_preproc.fit_transform(FeatureEngineer().transform(X_train))
    y_train_arr = y_train.to_numpy(dtype=float)

    for d in depths:
        reg = DecisionTreeRegressor(random_state=42, max_depth=d, min_samples_leaf=5)
        reg.fit(X_train_enc, y_train_arr)
        train_r2_curve.append(float(r2_score(y_train_arr, reg.predict(X_train_enc))))
        cv_scores = _cv_r2_scores_on_folds(cv_folds, max_depth=d, min_samples_leaf=5)
        cv_r2_curve.append(float(np.mean(cv_scores)))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)

    axes[0].plot(depths, train_r2_curve, marker="o", color="#1f4e79", linewidth=2, label="Train R²")
    axes[0].plot(depths, cv_r2_curve, marker="s", color="#d95f02", linewidth=2, label="5-Fold CV R²")
    if best_depth is not None:
        axes[0].axvline(best_depth, color="#27ae60", linestyle="--", linewidth=1.6, label=f"Best max_depth = {best_depth}")
    axes[0].set_title("Bias-Variance Tradeoff: Tree Depth vs. R²", fontweight="bold")
    axes[0].set_xlabel("max_depth")
    axes[0].set_ylabel("R² Score")
    axes[0].set_xticks(depths[::2])
    axes[0].set_ylim(0.5, 1.03)
    axes[0].legend()

    # Bar comparison: Train vs Test R^2 for Baseline vs Tuned
    labels = ["Baseline Tree\n(Unconstrained)", "Tuned Decision Tree\n(GridSearchCV)"]
    train_vals = [baseline_metrics["train"]["r2"], tuned_metrics["train"]["r2"]]
    test_vals = [baseline_metrics["test"]["r2"], tuned_metrics["test"]["r2"]]
    x = np.arange(len(labels))
    width = 0.34

    bars1 = axes[1].bar(x - width / 2, train_vals, width, label="Train R²", color="#4a90d9")
    bars2 = axes[1].bar(x + width / 2, test_vals, width, label="Test R²", color="#27ae60")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel("R² Score")
    axes[1].set_title("Overfitting Reduction: Baseline vs. Tuned Tree", fontweight="bold")
    axes[1].legend()

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        axes[1].annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")

    plt.suptitle("Decision Tree Hyperparameter Tuning & Generalization Analysis", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = FIGURES_DIR / "06_tree_depth_tuning.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_actual_vs_predicted_and_residuals(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    test_metrics: dict[str, float],
) -> Path:
    """Plot Actual vs Predicted prices and Residual diagnostics on the Test set."""
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # Actual vs Predicted
    axes[0].scatter(y_test, y_pred, alpha=0.65, color="#1f4e79", edgecolors="white", linewidth=0.5, s=42)
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideal Fit (y = x)")
    axes[0].xaxis.set_major_formatter(mtick.FuncFormatter(_currency_formatter))
    axes[0].yaxis.set_major_formatter(mtick.FuncFormatter(_currency_formatter))
    axes[0].set_title("Test Set: Actual vs. Predicted House Prices", fontweight="bold")
    axes[0].set_xlabel("Actual Sale Price (USD)")
    axes[0].set_ylabel("Predicted Sale Price (USD)")
    axes[0].legend(loc="upper left")
    axes[0].text(
        0.96,
        0.06,
        f"R² = {test_metrics['r2']:.4f}\nRMSE = ${test_metrics['rmse']:,.0f}\nMAE = ${test_metrics['mae']:,.0f}",
        transform=axes[0].transAxes,
        ha="right",
        va="bottom",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    # Residuals vs Predicted
    axes[1].scatter(y_pred, residuals, alpha=0.65, color="#d95f02", edgecolors="white", linewidth=0.5, s=42)
    axes[1].axhline(0, color="#222222", linestyle="--", linewidth=1.6)
    axes[1].xaxis.set_major_formatter(mtick.FuncFormatter(_currency_formatter))
    axes[1].yaxis.set_major_formatter(mtick.FuncFormatter(_currency_formatter))
    axes[1].set_title("Residuals vs. Predicted Sale Prices", fontweight="bold")
    axes[1].set_xlabel("Predicted Sale Price (USD)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")

    plt.suptitle("Model Evaluation Diagnostics (Held-Out Test Set)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = FIGURES_DIR / "07_actual_vs_predicted_and_residuals.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def plot_feature_importances(pipeline: Pipeline, top_n: int = 15) -> tuple[Path, list[dict[str, Any]]]:
    """Plot top N feature importances from the trained Decision Tree Regressor."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor: DecisionTreeRegressor = pipeline.named_steps["regressor"]
    feature_names = preprocessor.get_feature_names_out()
    importances = regressor.feature_importances_

    imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )

    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=300)
    sns.barplot(data=imp_df, x="importance", y="feature", color="#1f4e79", ax=ax)
    ax.set_title(f"Top {top_n} Most Important Features (Decision Tree Regressor)", fontweight="bold")
    ax.set_xlabel("Relative Importance (Variance Reduction)")
    ax.set_ylabel("Feature")

    for i, val in enumerate(imp_df["importance"]):
        ax.text(val + 0.004, i, f"{val:.3f}", va="center", fontsize=8.5)

    ax.set_xlim(0, imp_df["importance"].max() * 1.15)
    plt.tight_layout()
    out_path = FIGURES_DIR / "08_feature_importances.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)

    top_features = [
        {"feature": str(r["feature"]), "importance": round(float(r["importance"]), 4)}
        for _, r in imp_df.iterrows()
    ]
    return out_path, top_features


def plot_decision_tree_top_levels(pipeline: Pipeline) -> Path:
    """Visualize the top 3 levels of the fitted Decision Tree Regressor."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor: DecisionTreeRegressor = pipeline.named_steps["regressor"]
    feature_names = list(preprocessor.get_feature_names_out())

    fig, ax = plt.subplots(figsize=(26, 9.5), dpi=300)
    plot_tree(
        regressor,
        feature_names=feature_names,
        max_depth=3,
        filled=True,
        rounded=True,
        precision=0,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Top 3 Levels of Trained Decision Tree Regressor (Interpretable Split Rules)", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()
    out_path = FIGURES_DIR / "09_decision_tree_structure.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return out_path


def build_feature_metadata(cleaned_df: pd.DataFrame) -> dict[str, Any]:
    """Compute default baseline inputs and neighborhood reference stats for deployment."""
    X_raw = cleaned_df.drop(columns=["SalePrice"])
    defaults: dict[str, Any] = {}

    for col in X_raw.columns:
        if pd.api.types.is_numeric_dtype(X_raw[col]):
            defaults[col] = float(X_raw[col].median())
        else:
            mode_vals = X_raw[col].mode(dropna=True)
            defaults[col] = str(mode_vals.iloc[0]) if not mode_vals.empty else "None"

    neighborhood_stats = {}
    for nb, grp in cleaned_df.groupby("Neighborhood"):
        neighborhood_stats[str(nb)] = {
            "count": int(len(grp)),
            "median_price": round(float(grp["SalePrice"].median()), 2),
            "mean_price": round(float(grp["SalePrice"].mean()), 2),
            "median_gr_liv_area": round(float(grp["GrLivArea"].median()), 1),
            "median_overall_qual": int(round(float(grp["OverallQual"].median()))),
        }

    return {
        "feature_columns": X_raw.columns.tolist(),
        "defaults": defaults,
        "neighborhoods": sorted(neighborhood_stats.keys()),
        "neighborhood_stats": neighborhood_stats,
        "house_styles": sorted(cleaned_df["HouseStyle"].unique().tolist()),
        "ms_zonings": sorted(cleaned_df["MSZoning"].unique().tolist()),
        "quality_levels": ORDINAL_FEATURE_CATEGORIES["KitchenQual"][1:],  # Po, Fa, TA, Gd, Ex
        "dataset_price_range": {
            "min": round(float(cleaned_df["SalePrice"].min()), 2),
            "median": round(float(cleaned_df["SalePrice"].median()), 2),
            "max": round(float(cleaned_df["SalePrice"].max()), 2),
        },
    }


def compute_leaf_statistics(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, dict[str, float]]:
    """Record training SalePrice distribution inside each leaf node of the final tree."""
    X_eng = pipeline.named_steps["engineer"].transform(X_train)
    X_enc = pipeline.named_steps["preprocessor"].transform(X_eng)
    leaf_ids = pipeline.named_steps["regressor"].apply(X_enc)

    leaf_df = pd.DataFrame({"leaf_id": leaf_ids, "price": y_train.to_numpy(dtype=float)})
    stats: dict[str, dict[str, float]] = {}
    for leaf_id, grp in leaf_df.groupby("leaf_id"):
        prices = grp["price"]
        stats[str(int(leaf_id))] = {
            "sample_count": int(len(prices)),
            "mean_price": round(float(prices.mean()), 2),
            "median_price": round(float(prices.median()), 2),
            "min_price": round(float(prices.min()), 2),
            "max_price": round(float(prices.max()), 2),
            "p25_price": round(float(prices.quantile(0.25)), 2),
            "p75_price": round(float(prices.quantile(0.75)), 2),
        }
    return stats


def train_and_evaluate() -> dict[str, Any]:
    """Run full model training, GridSearchCV tuning, evaluation, and artifact export."""
    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found at {RAW_CSV_PATH}. Run collect_data.py first.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(RAW_CSV_PATH)
    cleaned_df, _ = clean_raw_housing_data(raw_df, remove_outliers=True)

    X = cleaned_df.drop(columns=["SalePrice"])
    y = cleaned_df["SalePrice"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_folds = prepare_cv_folds(X_train, y_train, cv)

    # 1. Baseline unconstrained Decision Tree
    baseline_pipe = _make_pipeline(X_train)
    baseline_pipe.fit(X_train, y_train)
    baseline_cv_r2 = _cv_r2_scores_on_folds(cv_folds)
    baseline_metrics = {
        "train": compute_regression_metrics(y_train.to_numpy(), baseline_pipe.predict(X_train)),
        "test": compute_regression_metrics(y_test.to_numpy(), baseline_pipe.predict(X_test)),
        "cv_5fold_r2_mean": round(float(np.mean(baseline_cv_r2)), 4),
        "cv_5fold_r2_std": round(float(np.std(baseline_cv_r2)), 4),
        "tree_depth": int(baseline_pipe.named_steps["regressor"].get_depth()),
        "leaf_count": int(baseline_pipe.named_steps["regressor"].get_n_leaves()),
    }

    # 2. Hyperparameter-Tuned Decision Tree via 5-Fold CV Grid Search
    param_grid = {
        "max_depth": [5, 6, 7, 8, 10, 12],
        "min_samples_split": [5, 10, 20],
        "min_samples_leaf": [3, 5, 8, 12],
        "ccp_alpha": [0.0, 5000.0, 25000.0],
    }

    best_score = -float("inf")
    best_params: dict[str, Any] = {}
    best_cv_scores: list[float] = []

    for params in ParameterGrid(param_grid):
        scores = _cv_r2_scores_on_folds(cv_folds, **params)
        mean_score = float(np.mean(scores))
        if mean_score > best_score:
            best_score = mean_score
            best_params = dict(params)
            best_cv_scores = scores

    best_pipe = _make_pipeline(X_train, **best_params)
    best_pipe.fit(X_train, y_train)
    best_tree: DecisionTreeRegressor = best_pipe.named_steps["regressor"]

    y_train_pred = best_pipe.predict(X_train)
    y_test_pred = best_pipe.predict(X_test)

    tuned_metrics = {
        "train": compute_regression_metrics(y_train.to_numpy(), y_train_pred),
        "test": compute_regression_metrics(y_test.to_numpy(), y_test_pred),
        "cv_5fold_r2_mean": round(float(np.mean(best_cv_scores)), 4),
        "cv_5fold_r2_std": round(float(np.std(best_cv_scores)), 4),
        "best_cv_score": round(best_score, 4),
        "best_params": best_params,
        "tree_depth": int(best_tree.get_depth()),
        "leaf_count": int(best_tree.get_n_leaves()),
    }

    # Generate diagnostic figures
    fig_depth = plot_depth_tuning_and_comparison(
        X_train, y_train, cv_folds, baseline_metrics, tuned_metrics, best_params.get("max_depth")
    )
    fig_diag = plot_actual_vs_predicted_and_residuals(
        y_test.to_numpy(), y_test_pred, tuned_metrics["test"]
    )
    fig_imp, top_features = plot_feature_importances(best_pipe, top_n=15)
    fig_tree = plot_decision_tree_top_levels(best_pipe)

    # Save trained pipeline & deployment metadata
    joblib.dump(best_pipe, MODEL_PATH)

    leaf_stats = compute_leaf_statistics(best_pipe, X_train, y_train)
    LEAF_STATS_PATH.write_text(json.dumps(leaf_stats, indent=2), encoding="utf-8")

    feature_metadata = build_feature_metadata(cleaned_df)
    FEATURE_METADATA_PATH.write_text(json.dumps(feature_metadata, indent=2), encoding="utf-8")

    results = {
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size_ratio": 0.20,
            "random_state": 42,
        },
        "baseline_decision_tree": baseline_metrics,
        "tuned_decision_tree": tuned_metrics,
        "top_feature_importances": top_features,
        "figures": [
            str(p.relative_to(PROJECT_ROOT)).replace("\\", "/")
            for p in (fig_depth, fig_diag, fig_imp, fig_tree)
        ],
    }

    METRICS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    summary = train_and_evaluate()
    print("=== Baseline Decision Tree ===")
    print(json.dumps(summary["baseline_decision_tree"], indent=2))
    print("\n=== Tuned Decision Tree (GridSearchCV) ===")
    print(json.dumps(summary["tuned_decision_tree"], indent=2))
