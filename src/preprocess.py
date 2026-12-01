"""Step 2: Data Preprocessing & Feature Engineering.

Cleans the raw Ames Housing dataset, handles structural and random missing
values, documents and removes extreme partial-sale outliers, engineers
composite domain features, and constructs a leak-free scikit-learn
ColumnTransformer for ordinal and one-hot categorical encoding.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV_PATH = PROJECT_ROOT / "data" / "ames_housing.csv"
CLEAN_CSV_PATH = PROJECT_ROOT / "data" / "ames_housing_cleaned.csv"
PREPROCESSING_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "preprocessing_summary.json"

# Columns where NA in the Ames Housing codebook explicitly means "Feature Absent"
NA_MEANS_NONE_COLS = [
    "PoolQC",
    "MiscFeature",
    "Alley",
    "Fence",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "MasVnrType",
]

NA_MEANS_ZERO_COLS = [
    "GarageYrBlt",
    "GarageArea",
    "GarageCars",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath",
    "MasVnrArea",
]

# Ordered quality scales for ordinal encoding
QUALITY_SCALE = ["Absent", "Po", "Fa", "TA", "Gd", "Ex"]
ORDINAL_FEATURE_CATEGORIES: dict[str, list[str]] = {
    "ExterQual": QUALITY_SCALE,
    "ExterCond": QUALITY_SCALE,
    "BsmtQual": QUALITY_SCALE,
    "BsmtCond": QUALITY_SCALE,
    "HeatingQC": QUALITY_SCALE,
    "KitchenQual": QUALITY_SCALE,
    "FireplaceQu": QUALITY_SCALE,
    "GarageQual": QUALITY_SCALE,
    "GarageCond": QUALITY_SCALE,
    "PoolQC": QUALITY_SCALE,
    "BsmtExposure": ["Absent", "No", "Mn", "Av", "Gd"],
    "GarageFinish": ["Absent", "Unf", "RFn", "Fin"],
    "LotShape": ["IR3", "IR2", "IR1", "Reg"],
    "LandSlope": ["Sev", "Mod", "Gtl"],
    "Functional": ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"],
}


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain-specific composite features inside the sklearn pipeline."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        bsmt_sf = pd.to_numeric(df.get("TotalBsmtSF", 0), errors="coerce").fillna(0)
        gr_liv = pd.to_numeric(df.get("GrLivArea", 0), errors="coerce").fillna(0)
        df["TotalSF"] = bsmt_sf + gr_liv

        yr_sold = pd.to_numeric(df.get("YrSold", 2010), errors="coerce").fillna(2010)
        yr_built = pd.to_numeric(df.get("YearBuilt", 1970), errors="coerce").fillna(1970)
        yr_remod = pd.to_numeric(df.get("YearRemodAdd", yr_built), errors="coerce").fillna(yr_built)

        df["HouseAge"] = (yr_sold - yr_built).clip(lower=0)
        df["RemodAge"] = (yr_sold - yr_remod).clip(lower=0)

        full_bath = pd.to_numeric(df.get("FullBath", 0), errors="coerce").fillna(0)
        half_bath = pd.to_numeric(df.get("HalfBath", 0), errors="coerce").fillna(0)
        bsmt_full = pd.to_numeric(df.get("BsmtFullBath", 0), errors="coerce").fillna(0)
        bsmt_half = pd.to_numeric(df.get("BsmtHalfBath", 0), errors="coerce").fillna(0)
        df["TotalBath"] = full_bath + 0.5 * half_bath + bsmt_full + 0.5 * bsmt_half

        garage_area = pd.to_numeric(df.get("GarageArea", 0), errors="coerce").fillna(0)
        df["HasGarage"] = (garage_area > 0).astype(int)
        df["HasBasement"] = (bsmt_sf > 0).astype(int)
        return df


def clean_raw_housing_data(
    df: pd.DataFrame, remove_outliers: bool = True
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw housing DataFrame and return cleaned DataFrame + audit report."""
    cleaned = df.copy()
    initial_rows = len(cleaned)
    initial_missing = int(cleaned.isna().sum().sum())

    # Drop identifier column if present
    dropped_cols = []
    if "Id" in cleaned.columns:
        cleaned = cleaned.drop(columns=["Id"])
        dropped_cols.append("Id")

    # Remove exact duplicate rows if any
    duplicates_removed = int(cleaned.duplicated().sum())
    if duplicates_removed > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Ensure MSSubClass is treated as categorical code rather than continuous numeric
    if "MSSubClass" in cleaned.columns:
        cleaned["MSSubClass"] = cleaned["MSSubClass"].astype(str)

    # Structural NA imputation: absence of feature (avoid literal 'None' which pandas reads back as NaN)
    for col in NA_MEANS_NONE_COLS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].fillna("Absent").replace("None", "Absent").astype(str)

    for col in NA_MEANS_ZERO_COLS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").fillna(0)

    # LotFrontage: impute using Neighborhood median, then global median
    if "LotFrontage" in cleaned.columns and "Neighborhood" in cleaned.columns:
        cleaned["LotFrontage"] = pd.to_numeric(cleaned["LotFrontage"], errors="coerce")
        cleaned["LotFrontage"] = cleaned.groupby("Neighborhood")["LotFrontage"].transform(
            lambda s: s.fillna(s.median())
        )
        cleaned["LotFrontage"] = cleaned["LotFrontage"].fillna(cleaned["LotFrontage"].median())

    # Remaining categorical columns: mode imputation
    cat_cols = cleaned.select_dtypes(exclude=["number"]).columns.tolist()
    for col in cat_cols:
        if cleaned[col].isna().any():
            mode_vals = cleaned[col].mode(dropna=True)
            fill_val = str(mode_vals.iloc[0]) if not mode_vals.empty else "Absent"
            cleaned[col] = cleaned[col].fillna(fill_val)
        cleaned[col] = cleaned[col].astype(str)

    # Remaining numeric columns: median imputation
    num_cols = cleaned.select_dtypes(include=["number"]).columns.tolist()
    for col in num_cols:
        if cleaned[col].isna().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    # Document & remove classic Ames Housing partial-sale extreme outliers
    outliers_removed = 0
    if remove_outliers and {"GrLivArea", "SalePrice"}.issubset(cleaned.columns):
        outlier_mask = (cleaned["GrLivArea"] > 4000) & (cleaned["SalePrice"] < 300000)
        outliers_removed = int(outlier_mask.sum())
        if outliers_removed > 0:
            cleaned = cleaned.loc[~outlier_mask].reset_index(drop=True)

    final_missing = int(cleaned.isna().sum().sum())

    audit = {
        "initial_rows": initial_rows,
        "final_rows": int(len(cleaned)),
        "initial_columns": int(df.shape[1]),
        "final_columns": int(cleaned.shape[1]),
        "dropped_columns": dropped_cols,
        "duplicates_removed": duplicates_removed,
        "outliers_removed": outliers_removed,
        "outlier_rule": "GrLivArea > 4000 and SalePrice < 300000 (Ames partial-sale anomalies)",
        "initial_missing_cells": initial_missing,
        "final_missing_cells": final_missing,
        "engineered_features": [
            "TotalSF",
            "HouseAge",
            "RemodAge",
            "TotalBath",
            "HasGarage",
            "HasBasement",
        ],
    }
    return cleaned, audit


def build_preprocessor(X_sample: pd.DataFrame) -> tuple[ColumnTransformer, dict[str, list[str]]]:
    """Construct a leak-free ColumnTransformer after FeatureEngineer."""
    engineered = FeatureEngineer().transform(X_sample)

    ordinal_cols = [c for c in ORDINAL_FEATURE_CATEGORIES if c in engineered.columns]
    nominal_cols = [
        c
        for c in engineered.select_dtypes(exclude=["number"]).columns
        if c not in ordinal_cols
    ]
    numeric_cols = engineered.select_dtypes(include=["number"]).columns.tolist()

    ordinal_categories = [ORDINAL_FEATURE_CATEGORIES[c] for c in ordinal_cols]

    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    ordinal_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=ordinal_categories,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )
    nominal_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("ord", ordinal_transformer, ordinal_cols),
            ("nom", nominal_transformer, nominal_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    feature_groups = {
        "numeric": numeric_cols,
        "ordinal": ordinal_cols,
        "nominal": nominal_cols,
    }
    return preprocessor, feature_groups


def run_preprocessing() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw CSV, clean, engineer preview columns, and export cleaned CSV."""
    if not RAW_CSV_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found at {RAW_CSV_PATH}. Run collect_data.py first.")

    raw_df = pd.read_csv(RAW_CSV_PATH)
    cleaned_df, audit = clean_raw_housing_data(raw_df, remove_outliers=True)

    # Save cleaned dataset including engineered features for EDA and transparency
    cleaned_with_eng = FeatureEngineer().transform(cleaned_df)
    CLEAN_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_with_eng.to_csv(CLEAN_CSV_PATH, index=False)

    # Record encoded feature dimensionality
    X_only = cleaned_df.drop(columns=["SalePrice"])
    preprocessor, groups = build_preprocessor(X_only)
    transformed = preprocessor.fit_transform(FeatureEngineer().transform(X_only))
    audit["numeric_feature_count"] = len(groups["numeric"])
    audit["ordinal_feature_count"] = len(groups["ordinal"])
    audit["nominal_feature_count"] = len(groups["nominal"])
    audit["encoded_feature_count"] = int(transformed.shape[1])

    PREPROCESSING_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    PREPROCESSING_SUMMARY_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return cleaned_df, audit


if __name__ == "__main__":
    df_clean, report = run_preprocessing()
    print(f"Cleaned dataset saved to {CLEAN_CSV_PATH} with shape {df_clean.shape}")
    print(json.dumps(report, indent=2))
