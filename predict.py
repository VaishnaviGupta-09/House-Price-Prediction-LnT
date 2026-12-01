"""Step 6 (CLI & Shared Inference): House Price Prediction Module.

Provides reusable inference helpers for both the Streamlit deployment app
and command-line single/batch CSV predictions.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "house_price_pipeline.joblib"
FEATURE_METADATA_PATH = MODELS_DIR / "feature_metadata.json"
LEAF_STATS_PATH = MODELS_DIR / "leaf_stats.json"


@lru_cache(maxsize=1)
def load_artifacts() -> tuple[Any, dict[str, Any], dict[str, dict[str, float]]]:
    """Load and cache the trained sklearn pipeline, feature defaults, and leaf stats."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run `python -m src.train_and_evaluate` first."
        )
    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(FEATURE_METADATA_PATH.read_text(encoding="utf-8"))
    leaf_stats = json.loads(LEAF_STATS_PATH.read_text(encoding="utf-8"))
    return pipeline, metadata, leaf_stats


def build_input_frame(overrides: dict[str, Any], metadata: dict[str, Any]) -> pd.DataFrame:
    """Build a complete single-row feature DataFrame using dataset baseline defaults."""
    row = dict(metadata["defaults"])
    for key, val in overrides.items():
        if key in row and val is not None:
            row[key] = val

    # Keep numeric types cleanly aligned
    df = pd.DataFrame([row])[metadata["feature_columns"]]
    return df


def predict_house_price(overrides: dict[str, Any]) -> dict[str, Any]:
    """Predict house sale price and return leaf-node and neighborhood context."""
    pipeline, metadata, leaf_stats = load_artifacts()
    input_df = build_input_frame(overrides, metadata)

    predicted_price = float(pipeline.predict(input_df)[0])
    X_eng = pipeline.named_steps["engineer"].transform(input_df)
    X_enc = pipeline.named_steps["preprocessor"].transform(X_eng)
    leaf_id = str(int(pipeline.named_steps["regressor"].apply(X_enc)[0]))
    leaf_info = leaf_stats.get(leaf_id, {})

    neighborhood = str(input_df["Neighborhood"].iloc[0])
    nb_stats = metadata.get("neighborhood_stats", {}).get(neighborhood, {})

    return {
        "predicted_price": round(predicted_price, 2),
        "leaf_id": int(leaf_id),
        "leaf_stats": leaf_info,
        "neighborhood": neighborhood,
        "neighborhood_stats": nb_stats,
        "engineered_summary": {
            "TotalSF": float(X_eng["TotalSF"].iloc[0]),
            "HouseAge": float(X_eng["HouseAge"].iloc[0]),
            "TotalBath": float(X_eng["TotalBath"].iloc[0]),
        },
    }


def predict_batch_csv(input_csv: Path, output_csv: Path) -> pd.DataFrame:
    """Run predictions on a CSV file and write predictions to output_csv."""
    pipeline, metadata, _ = load_artifacts()
    raw_df = pd.read_csv(input_csv)

    filled_rows = []
    for _, r in raw_df.iterrows():
        overrides = {k: v for k, v in r.to_dict().items() if pd.notna(v)}
        filled_rows.append(build_input_frame(overrides, metadata))

    batch_df = pd.concat(filled_rows, ignore_index=True)
    preds = pipeline.predict(batch_df)

    out_df = raw_df.copy()
    out_df["PredictedSalePrice"] = [round(float(p), 2) for p in preds]
    out_df.to_csv(output_csv, index=False)
    return out_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict house prices using trained Decision Tree model.")
    parser.add_argument("--json", type=str, help="JSON object of property feature overrides.")
    parser.add_argument("--sqft", type=float, help="Above-grade living area in sq ft (GrLivArea).")
    parser.add_argument("--basement-sqft", type=float, help="Total basement area in sq ft (TotalBsmtSF).")
    parser.add_argument("--lot-area", type=float, help="Lot size in sq ft (LotArea).")
    parser.add_argument("--bedrooms", type=int, help="Number of bedrooms above grade (BedroomAbvGr).")
    parser.add_argument("--bathrooms", type=int, help="Full bathrooms above grade (FullBath).")
    parser.add_argument("--neighborhood", type=str, help="Ames neighborhood code (e.g., CollgCr, NridgHt).")
    parser.add_argument("--quality", type=int, help="Overall material & finish quality 1-10 (OverallQual).")
    parser.add_argument("--year-built", type=int, help="Original construction year (YearBuilt).")
    parser.add_argument("--garage-cars", type=int, help="Garage capacity in cars (GarageCars).")
    parser.add_argument("--input-csv", type=Path, help="Input CSV path for batch prediction.")
    parser.add_argument("--output-csv", type=Path, help="Output CSV path for batch prediction.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.input_csv:
        out_path = args.output_csv or args.input_csv.with_name(f"{args.input_csv.stem}_predictions.csv")
        out_df = predict_batch_csv(args.input_csv, out_path)
        print(f"Saved {len(out_df)} predictions to {out_path}")
        return

    overrides: dict[str, Any] = {}
    if args.json:
        overrides.update(json.loads(args.json))

    flag_map = {
        "GrLivArea": args.sqft,
        "TotalBsmtSF": args.basement_sqft,
        "LotArea": args.lot_area,
        "BedroomAbvGr": args.bedrooms,
        "FullBath": args.bathrooms,
        "Neighborhood": args.neighborhood,
        "OverallQual": args.quality,
        "YearBuilt": args.year_built,
        "GarageCars": args.garage_cars,
    }
    for col, val in flag_map.items():
        if val is not None:
            overrides[col] = val

    result = predict_house_price(overrides)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
