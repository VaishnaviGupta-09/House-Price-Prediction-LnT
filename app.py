"""Step 6 (Web Deployment): Interactive House Price Prediction System.

Built with Streamlit using the trained Decision Tree Regression pipeline.
Run via: streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from predict import build_input_frame, load_artifacts, predict_house_price

PROJECT_ROOT = Path(__file__).resolve().parent
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics.json"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

NEIGHBORHOOD_LABELS = {
    "Blmngtn": "Bloomington Heights (Blmngtn)",
    "Blueste": "Bluestem (Blueste)",
    "BrDale": "Briardale (BrDale)",
    "BrkSide": "Brookside (BrkSide)",
    "ClearCr": "Clear Creek (ClearCr)",
    "CollgCr": "College Creek (CollgCr)",
    "Crawfor": "Crawford (Crawfor)",
    "Edwards": "Edwards (Edwards)",
    "Gilbert": "Gilbert (Gilbert)",
    "IDOTRR": "Iowa DOT & Rail Road (IDOTRR)",
    "MeadowV": "Meadow Village (MeadowV)",
    "Mitchel": "Mitchell (Mitchel)",
    "NAmes": "North Ames (NAmes)",
    "NPkVill": "Northpark Villa (NPkVill)",
    "NWAmes": "Northwest Ames (NWAmes)",
    "NoRidge": "Northridge (NoRidge)",
    "NridgHt": "Northridge Heights (NridgHt)",
    "OldTown": "Old Town (OldTown)",
    "SWISU": "South & West of ISU (SWISU)",
    "Sawyer": "Sawyer (Sawyer)",
    "SawyerW": "Sawyer West (SawyerW)",
    "Somerst": "Somerset (Somerst)",
    "StoneBr": "Stone Brook (StoneBr)",
    "Timber": "Timberland (Timber)",
    "Veenker": "Veenker (Veenker)",
}

QUALITY_LABELS = {
    "Ex": "Ex - Excellent",
    "Gd": "Gd - Good",
    "TA": "TA - Typical / Average",
    "Fa": "Fa - Fair",
    "Po": "Po - Poor",
}

st.set_page_config(
    page_title="House Price Prediction System | Project-3",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .price-hero {
        background: linear-gradient(135deg, #1b3b6f 0%, #2b6cb0 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(27, 59, 111, 0.22);
    }
    .price-hero h1 {
        margin: 0.2rem 0 0.3rem 0;
        font-size: 2.6rem;
        font-weight: 700;
        color: #ffffff;
    }
    .price-hero p {
        margin: 0;
        opacity: 0.9;
        font-size: 0.95rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def main() -> None:
    pipeline, metadata, _ = load_artifacts()
    defaults = metadata["defaults"]
    neighborhoods = metadata["neighborhoods"]
    nb_stats = metadata["neighborhood_stats"]

    st.title("🏠 House Price Prediction System")
    st.caption(
        "L&T EduTech Project-3 • Decision Tree Regression trained on the Ames Housing Dataset"
    )

    tab_predict, tab_insights, tab_batch = st.tabs(
        ["🔮 Single House Predictor", "📊 Model Performance & EDA", "📁 Batch CSV Prediction"]
    )

    with st.sidebar:
        st.header("🏡 Property Features")
        st.markdown("Adjust key features below to estimate market sale price:")

        st.subheader("1. Size & Layout")
        gr_liv_area = st.slider(
            "Above-Grade Living Area (Sq Ft)",
            min_value=400,
            max_value=4500,
            value=int(defaults.get("GrLivArea", 1500)),
            step=25,
        )
        total_bsmt_sf = st.slider(
            "Total Basement Area (Sq Ft)",
            min_value=0,
            max_value=3200,
            value=int(defaults.get("TotalBsmtSF", 990)),
            step=25,
        )
        lot_area = st.number_input(
            "Lot Area (Sq Ft)",
            min_value=1300,
            max_value=100000,
            value=int(defaults.get("LotArea", 9478)),
            step=250,
        )
        c1, c2 = st.columns(2)
        with c1:
            bedrooms = st.number_input("Bedrooms", min_value=0, max_value=8, value=int(defaults.get("BedroomAbvGr", 3)))
            full_bath = st.number_input("Full Baths", min_value=0, max_value=4, value=int(defaults.get("FullBath", 2)))
        with c2:
            half_bath = st.number_input("Half Baths", min_value=0, max_value=3, value=int(defaults.get("HalfBath", 0)))
            garage_cars = st.number_input("Garage Cars", min_value=0, max_value=4, value=int(defaults.get("GarageCars", 2)))

        st.subheader("2. Location & Style")
        default_nb_idx = neighborhoods.index("CollgCr") if "CollgCr" in neighborhoods else 0
        neighborhood = st.selectbox(
            "Neighborhood (Location)",
            options=neighborhoods,
            index=default_nb_idx,
            format_func=lambda k: NEIGHBORHOOD_LABELS.get(k, k),
        )
        house_style = st.selectbox(
            "House Style",
            options=metadata["house_styles"],
            index=metadata["house_styles"].index(defaults["HouseStyle"])
            if defaults.get("HouseStyle") in metadata["house_styles"]
            else 0,
        )
        ms_zoning = st.selectbox(
            "Zoning Classification",
            options=metadata["ms_zonings"],
            index=metadata["ms_zonings"].index(defaults["MSZoning"])
            if defaults.get("MSZoning") in metadata["ms_zonings"]
            else 0,
        )

        st.subheader("3. Quality, Age & Amenities")
        overall_qual = st.slider(
            "Overall Material & Finish Quality (1-10)",
            min_value=1,
            max_value=10,
            value=int(defaults.get("OverallQual", 6)),
        )
        overall_cond = st.slider(
            "Overall Condition (1-10)",
            min_value=1,
            max_value=10,
            value=int(defaults.get("OverallCond", 5)),
        )
        year_built = st.slider(
            "Year Built",
            min_value=1875,
            max_value=2010,
            value=int(defaults.get("YearBuilt", 1973)),
        )
        year_remod = st.slider(
            "Year Remodeled",
            min_value=year_built,
            max_value=2010,
            value=max(year_built, int(defaults.get("YearRemodAdd", 1994))),
        )
        qual_opts = ["Ex", "Gd", "TA", "Fa", "Po"]
        kitchen_qual = st.selectbox(
            "Kitchen Quality",
            options=qual_opts,
            index=qual_opts.index(defaults.get("KitchenQual", "TA"))
            if defaults.get("KitchenQual", "TA") in qual_opts
            else 2,
            format_func=lambda k: QUALITY_LABELS.get(k, k),
        )
        exter_qual = st.selectbox(
            "Exterior Quality",
            options=qual_opts,
            index=qual_opts.index(defaults.get("ExterQual", "TA"))
            if defaults.get("ExterQual", "TA") in qual_opts
            else 2,
            format_func=lambda k: QUALITY_LABELS.get(k, k),
        )
        fireplaces = st.number_input("Fireplaces", min_value=0, max_value=4, value=int(defaults.get("Fireplaces", 1)))
        central_air = st.radio("Central Air Conditioning", options=["Y", "N"], horizontal=True)

    user_overrides = {
        "GrLivArea": gr_liv_area,
        "1stFlrSF": min(gr_liv_area, max(400, int(gr_liv_area * 0.65))) if "2Story" in house_style else gr_liv_area,
        "2ndFlrSF": max(0, gr_liv_area - int(gr_liv_area * 0.65)) if "2Story" in house_style else 0,
        "TotalBsmtSF": total_bsmt_sf,
        "LotArea": lot_area,
        "BedroomAbvGr": bedrooms,
        "FullBath": full_bath,
        "HalfBath": half_bath,
        "GarageCars": garage_cars,
        "GarageArea": garage_cars * 260,
        "Neighborhood": neighborhood,
        "HouseStyle": house_style,
        "MSZoning": ms_zoning,
        "OverallQual": overall_qual,
        "OverallCond": overall_cond,
        "YearBuilt": year_built,
        "YearRemodAdd": year_remod,
        "KitchenQual": kitchen_qual,
        "ExterQual": exter_qual,
        "Fireplaces": fireplaces,
        "CentralAir": central_air,
    }

    with tab_predict:
        prediction = predict_house_price(user_overrides)
        pred_price = prediction["predicted_price"]
        leaf = prediction["leaf_stats"]
        nb = prediction["neighborhood_stats"]
        eng = prediction["engineered_summary"]

        nb_median = nb.get("median_price", metadata["dataset_price_range"]["median"])
        diff_pct = ((pred_price - nb_median) / nb_median * 100) if nb_median else 0.0

        st.markdown(
            f"""
            <div class="price-hero">
                <p>ESTIMATED MARKET VALUE ({NEIGHBORHOOD_LABELS.get(neighborhood, neighborhood)})</p>
                <h1>${pred_price:,.0f}</h1>
                <p>Decision Tree Leaf #{prediction["leaf_id"]} • Total Living + Basement: {eng["TotalSF"]:,.0f} sq ft • Total Bathrooms: {eng["TotalBath"]:.1f}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Price", f"${pred_price:,.0f}", f"{diff_pct:+.1f}% vs. {neighborhood} median")
        m2.metric("Neighborhood Median", f"${nb_median:,.0f}", f"{nb.get('count', 0)} homes in dataset")
        if leaf:
            m3.metric("Leaf Node IQR (25th-75th)", f"${leaf['p25_price']:,.0f} - ${leaf['p75_price']:,.0f}")
            m4.metric("Comparable Leaf Samples", f"{int(leaf['sample_count'])} homes", f"Range: ${leaf['min_price']:,.0f}-${leaf['max_price']:,.0f}")

        st.divider()
        col_left, col_right = st.columns([1.3, 1])

        with col_left:
            st.subheader("Neighborhood Price Comparison")
            nb_df = pd.DataFrame(
                [
                    {
                        "Neighborhood": k,
                        "Median Price ($)": v["median_price"],
                        "Selected": "Selected Neighborhood" if k == neighborhood else "Other Neighborhoods",
                    }
                    for k, v in nb_stats.items()
                ]
            ).sort_values("Median Price ($)", ascending=True)
            st.bar_chart(nb_df.set_index("Neighborhood")["Median Price ($)"], height=360)

        with col_right:
            st.subheader("Property Summary Sent to Pipeline")
            summary_rows = [
                ("Total Square Footage (TotalSF)", f"{eng['TotalSF']:,.0f} sq ft"),
                ("Above-Grade Living Area", f"{gr_liv_area:,.0f} sq ft"),
                ("Basement Area", f"{total_bsmt_sf:,.0f} sq ft"),
                ("Lot Size", f"{lot_area:,.0f} sq ft"),
                ("Bedrooms / Total Bathrooms", f"{bedrooms} bed / {eng['TotalBath']:.1f} bath"),
                ("Overall Quality / Condition", f"{overall_qual}/10 qual, {overall_cond}/10 cond"),
                ("House Age (at sale baseline)", f"{eng['HouseAge']:.0f} years (Built {year_built})"),
                ("Garage Capacity", f"{garage_cars} cars (~{garage_cars * 260} sq ft)"),
                ("Kitchen / Exterior Quality", f"{kitchen_qual} / {exter_qual}"),
            ]
            st.dataframe(
                pd.DataFrame(summary_rows, columns=["Feature", "Value"]),
                width="stretch",
                hide_index=True,
            )

    with tab_insights:
        st.subheader("Decision Tree Model Performance & Diagnostics")
        if METRICS_PATH.exists():
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            base_test = metrics["baseline_decision_tree"]["test"]
            tuned_test = metrics["tuned_decision_tree"]["test"]
            tuned_cv = metrics["tuned_decision_tree"]["cv_5fold_r2_mean"]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Tuned Test R²", f"{tuned_test['r2']:.4f}", f"+{tuned_test['r2'] - base_test['r2']:.4f} vs baseline")
            k2.metric("5-Fold CV R²", f"{tuned_cv:.4f}", f"Depth = {metrics['tuned_decision_tree']['tree_depth']}")
            k3.metric("Test RMSE", f"${tuned_test['rmse']:,.0f}", f"${tuned_test['rmse'] - base_test['rmse']:,.0f} vs baseline")
            k4.metric("Test MAE / MAPE", f"${tuned_test['mae']:,.0f}", f"{tuned_test['mape_pct']:.2f}% MAPE")

        chart_files = sorted(FIGURES_DIR.glob("*.png"))
        for i in range(0, len(chart_files), 2):
            cols = st.columns(2)
            for j, col in enumerate(cols):
                if i + j < len(chart_files):
                    img_path = chart_files[i + j]
                    col.image(str(img_path), caption=img_path.stem.replace("_", " ").title(), width="stretch")

    with tab_batch:
        st.subheader("Batch House Price Prediction (CSV Upload)")
        st.markdown(
            "Upload a CSV file containing any subset of Ames Housing feature columns "
            "(e.g., `GrLivArea`, `TotalBsmtSF`, `BedroomAbvGr`, `Neighborhood`, `OverallQual`, `YearBuilt`). "
            "Missing columns automatically fall back to dataset medians/modes."
        )
        uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
        if uploaded_file is not None:
            raw_batch = pd.read_csv(uploaded_file)
            filled_rows = []
            for _, r in raw_batch.iterrows():
                ov = {k: v for k, v in r.to_dict().items() if pd.notna(v)}
                filled_rows.append(build_input_frame(ov, metadata))
            batch_df = pd.concat(filled_rows, ignore_index=True)
            preds = pipeline.predict(batch_df)
            out_df = raw_batch.copy()
            out_df["PredictedSalePrice"] = [round(float(p), 2) for p in preds]
            st.success(f"Generated predictions for {len(out_df)} properties.")
            st.dataframe(out_df.head(50), width="stretch")
            st.download_button(
                label="Download Predictions CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="predicted_house_prices.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
