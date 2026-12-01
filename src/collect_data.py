"""Step 1: Data Collection.

Downloads the Ames Housing / Kaggle House Prices dataset via OpenML
(with HTTP CSV fallbacks), saves it locally in CSV format, and records
dataset summary metadata for downstream preprocessing and reporting.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
RAW_CSV_PATH = DATA_DIR / "ames_housing.csv"
DATA_SUMMARY_PATH = OUTPUTS_DIR / "data_summary.json"

FALLBACK_CSV_URLS = [
    "https://raw.githubusercontent.com/wblakecannon/ames/master/data/housing.csv",
    "https://raw.githubusercontent.com/uc-bana-4080/data/main/ames_raw.csv",
]


def normalize_ames_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names if coming from a space-separated Ames mirror."""
    rename_map = {
        "Gr Liv Area": "GrLivArea",
        "Bedroom AbvGr": "BedroomAbvGr",
        "Full Bath": "FullBath",
        "Half Bath": "HalfBath",
        "Total Bsmt SF": "TotalBsmtSF",
        "Lot Area": "LotArea",
        "Lot Frontage": "LotFrontage",
        "Overall Qual": "OverallQual",
        "Overall Cond": "OverallCond",
        "Year Built": "YearBuilt",
        "Year Remod/Add": "YearRemodAdd",
        "Garage Cars": "GarageCars",
        "Garage Area": "GarageArea",
        "Kitchen Qual": "KitchenQual",
        "Exter Qual": "ExterQual",
        "Bsmt Qual": "BsmtQual",
        "MS Zoning": "MSZoning",
        "MS SubClass": "MSSubClass",
        "House Style": "HouseStyle",
        "Sale Condition": "SaleCondition",
        "1st Flr SF": "1stFlrSF",
        "2nd Flr SF": "2ndFlrSF",
        "Fireplaces": "Fireplaces",
        "Neighborhood": "Neighborhood",
        "SalePrice": "SalePrice",
    }
    cleaned_cols = {}
    for col in df.columns:
        if col in rename_map:
            cleaned_cols[col] = rename_map[col]
        else:
            cleaned_cols[col] = col.replace(" ", "").replace("/", "")
    return df.rename(columns=cleaned_cols)


def fetch_housing_dataset(force_download: bool = False) -> pd.DataFrame:
    """Fetch the housing dataset and persist it to data/ames_housing.csv."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    if RAW_CSV_PATH.exists() and not force_download:
        df = pd.read_csv(RAW_CSV_PATH)
        source_used = f"Local cache ({RAW_CSV_PATH.name})"
    else:
        df = None
        source_used = ""

        # Primary source: OpenML 'house_prices' (Kaggle House Prices / Ames Housing)
        try:
            from sklearn.datasets import fetch_openml

            housing = fetch_openml(name="house_prices", as_frame=True, parser="auto")
            df = housing.frame.copy()
            source_used = "OpenML (dataset: house_prices / Ames Housing)"
        except Exception as exc:
            print(f"[collect_data] OpenML fetch failed ({exc}); trying CSV mirrors...")

        # Fallback CSV mirrors
        if df is None:
            for url in FALLBACK_CSV_URLS:
                try:
                    df = pd.read_csv(url)
                    df = normalize_ames_columns(df)
                    source_used = f"GitHub CSV mirror ({url})"
                    break
                except Exception as exc:
                    print(f"[collect_data] Mirror {url} failed: {exc}")

        if df is None:
            raise RuntimeError(
                "Unable to download housing dataset from OpenML or fallback CSV mirrors."
            )

        df.to_csv(RAW_CSV_PATH, index=False)

    summary = build_data_summary(df, source_used)
    DATA_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return df


def build_data_summary(df: pd.DataFrame, source_used: str) -> dict[str, Any]:
    """Build structured summary statistics for the collected dataset."""
    missing_counts = df.isna().sum()
    missing_nonzero = missing_counts[missing_counts > 0].sort_values(ascending=False)

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=["number"]).columns.tolist()

    target_stats = {}
    if "SalePrice" in df.columns:
        sp = df["SalePrice"].dropna()
        target_stats = {
            "count": int(sp.count()),
            "mean": round(float(sp.mean()), 2),
            "std": round(float(sp.std()), 2),
            "min": round(float(sp.min()), 2),
            "q25": round(float(sp.quantile(0.25)), 2),
            "median": round(float(sp.median()), 2),
            "q75": round(float(sp.quantile(0.75)), 2),
            "max": round(float(sp.max()), 2),
            "skewness": round(float(sp.skew()), 4),
        }

    return {
        "source": source_used,
        "csv_path": str(RAW_CSV_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_column_count": len(numeric_cols),
        "categorical_column_count": len(categorical_cols),
        "columns_with_missing_values": int(len(missing_nonzero)),
        "total_missing_cells": int(missing_counts.sum()),
        "top_missing_columns": [
            {
                "column": str(col),
                "missing_count": int(cnt),
                "missing_pct": round(float(cnt / len(df) * 100), 2),
            }
            for col, cnt in missing_nonzero.head(15).items()
        ],
        "target_stats": target_stats,
    }


if __name__ == "__main__":
    dataframe = fetch_housing_dataset()
    print(f"Dataset saved to {RAW_CSV_PATH} with shape {dataframe.shape}")
    print(f"Summary saved to {DATA_SUMMARY_PATH}")
