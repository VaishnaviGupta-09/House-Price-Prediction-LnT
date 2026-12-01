"""Automated tests for the House Price Prediction ML pipeline and inference."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from predict import load_artifacts, predict_house_price
from src.preprocess import FeatureEngineer, clean_raw_housing_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_datasets_exist_and_valid() -> None:
    raw_path = PROJECT_ROOT / "data" / "ames_housing.csv"
    clean_path = PROJECT_ROOT / "data" / "ames_housing_cleaned.csv"
    assert raw_path.exists(), "Raw CSV dataset missing"
    assert clean_path.exists(), "Cleaned CSV dataset missing"

    clean_df = pd.read_csv(clean_path)
    required_cols = [
        "GrLivArea",
        "TotalBsmtSF",
        "BedroomAbvGr",
        "FullBath",
        "Neighborhood",
        "OverallQual",
        "YearBuilt",
        "TotalSF",
        "HouseAge",
        "TotalBath",
        "SalePrice",
    ]
    for col in required_cols:
        assert col in clean_df.columns, f"Missing expected column: {col}"
    assert int(clean_df.isna().sum().sum()) == 0, "Cleaned CSV still contains missing values"


def test_preprocessing_and_feature_engineering() -> None:
    raw_df = pd.read_csv(PROJECT_ROOT / "data" / "ames_housing.csv")
    cleaned_df, audit = clean_raw_housing_data(raw_df, remove_outliers=True)
    assert audit["final_missing_cells"] == 0
    assert "Id" not in cleaned_df.columns

    eng_df = FeatureEngineer().transform(cleaned_df.head(5))
    for i in range(5):
        expected_sf = cleaned_df.loc[i, "TotalBsmtSF"] + cleaned_df.loc[i, "GrLivArea"]
        assert eng_df.loc[i, "TotalSF"] == expected_sf
        assert eng_df.loc[i, "HouseAge"] >= 0


def test_trained_pipeline_and_prediction() -> None:
    pipeline, metadata, _ = load_artifacts()
    assert pipeline is not None
    assert len(metadata["neighborhoods"]) >= 20

    modest = predict_house_price(
        {
            "GrLivArea": 1000,
            "TotalBsmtSF": 500,
            "BedroomAbvGr": 2,
            "FullBath": 1,
            "OverallQual": 4,
            "Neighborhood": "OldTown",
            "YearBuilt": 1950,
        }
    )
    luxury = predict_house_price(
        {
            "GrLivArea": 2800,
            "TotalBsmtSF": 1600,
            "BedroomAbvGr": 4,
            "FullBath": 3,
            "OverallQual": 9,
            "Neighborhood": "NridgHt",
            "YearBuilt": 2008,
        }
    )

    assert modest["predicted_price"] > 30000
    assert luxury["predicted_price"] > modest["predicted_price"]
    assert "leaf_id" in luxury
    assert luxury["engineered_summary"]["TotalSF"] == 4400.0


def test_metrics_and_figures_generated() -> None:
    metrics_path = PROJECT_ROOT / "outputs" / "metrics.json"
    assert metrics_path.exists()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    tuned_r2 = metrics["tuned_decision_tree"]["test"]["r2"]
    assert tuned_r2 > 0.65, f"Unexpectedly low test R^2: {tuned_r2}"

    figures = list((PROJECT_ROOT / "outputs" / "figures").glob("*.png"))
    assert len(figures) >= 9
