"""Generate the final submission PDF report for L&T EduTech Project-3.

Compiles computed dataset profiles, EDA statistics, model metrics, figures,
and full source code into a clean, publication-style HTML document and renders
it to PDF via headless Chrome or Edge.
"""

from __future__ import annotations

import base64
import html
import json
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORT_DIR = PROJECT_ROOT / "report"
HTML_PATH = REPORT_DIR / "report.html"
PDF_PATH = PROJECT_ROOT / "Project_3_House_Price_Prediction_Report.pdf"

BROWSER_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]

SOURCE_FILES = [
    ("Listing A.1 — Data Collection", PROJECT_ROOT / "src" / "collect_data.py"),
    ("Listing A.2 — Data Preprocessing & Feature Engineering", PROJECT_ROOT / "src" / "preprocess.py"),
    ("Listing A.3 — Exploratory Data Analysis", PROJECT_ROOT / "src" / "eda.py"),
    ("Listing A.4 — Model Training & Evaluation", PROJECT_ROOT / "src" / "train_and_evaluate.py"),
    ("Listing A.5 — CLI & Inference Module", PROJECT_ROOT / "predict.py"),
    ("Listing A.6 — Streamlit Web Application", PROJECT_ROOT / "app.py"),
]


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _img_to_data_uri(img_path: Path) -> str:
    encoded = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _render_figure(filename: str, caption: str, max_height_px: int = 430) -> str:
    img_path = FIGURES_DIR / filename
    if not img_path.exists():
        return ""
    uri = _img_to_data_uri(img_path)
    return f"""
    <figure class="figure-block">
        <img src="{uri}" alt="{html.escape(caption)}" style="max-height:{max_height_px}px;" />
        <figcaption>{html.escape(caption)}</figcaption>
    </figure>
    """


def _render_code_section(title: str, file_path: Path, formatter: HtmlFormatter) -> str:
    code = file_path.read_text(encoding="utf-8")
    rel = str(file_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    highlighted = highlight(code, PythonLexer(), formatter)
    return f"""
    <div class="listing-block">
        <div class="listing-caption">{html.escape(title)} (<code>{html.escape(rel)}</code>)</div>
        {highlighted}
    </div>
    """


def build_html_report() -> str:
    data_sum = _load_json(OUTPUTS_DIR / "data_summary.json")
    prep_sum = _load_json(OUTPUTS_DIR / "preprocessing_summary.json")
    eda_sum = _load_json(OUTPUTS_DIR / "eda_summary.json")
    metrics = _load_json(OUTPUTS_DIR / "metrics.json")

    base = metrics["baseline_decision_tree"]
    tuned = metrics["tuned_decision_tree"]
    split_info = metrics["split"]
    target_stats = data_sum["target_stats"]

    formatter = HtmlFormatter(style="default", noclasses=False, cssclass="highlight")
    pygments_css = formatter.get_style_defs(".highlight")

    missing_rows_html = "\n".join(
        f"<tr><td><code>{html.escape(m['column'])}</code></td>"
        f"<td class='num'>{m['missing_count']:,}</td>"
        f"<td class='num'>{m['missing_pct']:.2f}%</td></tr>"
        for m in data_sum["top_missing_columns"][:10]
    )

    corr_rows_html = "\n".join(
        f"<tr><td><code>{html.escape(c['feature'])}</code></td>"
        f"<td class='num'>{c['pearson_r']:+.4f}</td></tr>"
        for c in eda_sum["top_correlations_with_sale_price"][:10]
    )

    top_nb_html = "\n".join(
        f"<tr><td>{html.escape(n['neighborhood'])}</td>"
        f"<td class='num'>{n['count']}</td>"
        f"<td class='num'>${n['median_price']:,.0f}</td>"
        f"<td class='num'>${n['mean_price']:,.0f}</td></tr>"
        for n in eda_sum["top_5_neighborhoods"]
    )
    bot_nb_html = "\n".join(
        f"<tr><td>{html.escape(n['neighborhood'])}</td>"
        f"<td class='num'>{n['count']}</td>"
        f"<td class='num'>${n['median_price']:,.0f}</td>"
        f"<td class='num'>${n['mean_price']:,.0f}</td></tr>"
        for n in eda_sum["bottom_5_neighborhoods"]
    )

    imp_rows_html = "\n".join(
        f"<tr><td class='num'>{idx + 1}</td>"
        f"<td><code>{html.escape(f['feature'])}</code></td>"
        f"<td class='num'>{f['importance']:.4f} ({f['importance']*100:.1f}%)</td></tr>"
        for idx, f in enumerate(metrics["top_feature_importances"][:10])
    )

    best_params_html = ", ".join(
        f"<code>{html.escape(str(k))}={html.escape(str(v))}</code>"
        for k, v in tuned["best_params"].items()
    )

    code_sections_html = "\n".join(
        _render_code_section(title, path, formatter) for title, path in SOURCE_FILES
    )

    today_str = date.today().strftime("%B %d, %Y")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Project-3: Predicting House Prices Based on Features</title>
<style>
@page {{
    size: A4;
    margin: 20mm 17mm 20mm 17mm;
    @top-left {{
        content: "Project-3: Predicting House Prices Based on Features";
        font-family: "Segoe UI", Arial, sans-serif;
        font-size: 8.5pt;
        color: #555555;
    }}
    @top-right {{
        content: "L&T EduTech";
        font-family: "Segoe UI", Arial, sans-serif;
        font-size: 8.5pt;
        color: #555555;
    }}
    @bottom-center {{
        content: counter(page) " / " counter(pages);
        font-family: "Segoe UI", Arial, sans-serif;
        font-size: 8.5pt;
        color: #555555;
    }}
}}
@page :first {{
    @top-left {{ content: normal; }}
    @top-right {{ content: normal; }}
    @bottom-center {{ content: normal; }}
}}
* {{
    box-sizing: border-box;
}}
body {{
    font-family: "Georgia", "Cambria", "Times New Roman", serif;
    font-size: 10.2pt;
    line-height: 1.52;
    color: #1a1a1a;
    margin: 0;
    padding: 0;
}}
h1, h2, h3, h4 {{
    font-family: "Calibri", "Segoe UI", Arial, sans-serif;
    color: #111111;
    page-break-after: avoid;
}}
h2 {{
    font-size: 13.5pt;
    font-weight: 700;
    border-bottom: 1pt solid #333333;
    padding-bottom: 3px;
    margin-top: 1.5em;
    margin-bottom: 0.55em;
}}
h3 {{
    font-size: 11pt;
    font-weight: 700;
    margin-top: 1.1em;
    margin-bottom: 0.35em;
}}
p {{
    margin: 0.45em 0 0.7em 0;
    text-align: justify;
}}
ul, ol {{
    margin: 0.35em 0 0.75em 1.4em;
    padding: 0;
}}
li {{
    margin-bottom: 0.3em;
}}
code {{
    font-family: Consolas, "Courier New", monospace;
    font-size: 8.7pt;
    background: #f5f5f5;
    padding: 1px 3px;
    border-radius: 2px;
    color: #111111;
}}

/* Title Page */
.title-page {{
    page-break-after: always;
    padding-top: 26mm;
}}
.institution-line {{
    font-family: "Calibri", "Segoe UI", Arial, sans-serif;
    font-size: 10.5pt;
    font-weight: 600;
    letter-spacing: 0.6px;
    text-transform: uppercase;
    color: #444444;
    margin-bottom: 8px;
}}
.title-rule-top {{
    border: none;
    border-top: 2pt solid #111111;
    margin: 0 0 18px 0;
}}
.title-rule-bottom {{
    border: none;
    border-top: 1pt solid #111111;
    margin: 18px 0 24px 0;
}}
.report-title {{
    font-family: "Calibri", "Segoe UI", Arial, sans-serif;
    font-size: 23pt;
    line-height: 1.2;
    font-weight: 700;
    color: #111111;
    margin: 0 0 8px 0;
}}
.report-subtitle {{
    font-family: "Georgia", serif;
    font-size: 11.5pt;
    font-style: italic;
    color: #333333;
    margin: 0;
}}
.abstract-box {{
    margin: 22px 0 26px 0;
    padding: 0 6mm;
}}
.abstract-box h3 {{
    font-size: 10.5pt;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin-bottom: 6px;
}}
.meta-table {{
    width: 100%;
    border-collapse: collapse;
    margin-top: 18px;
    font-size: 9.6pt;
    border-top: 1.2pt solid #222222;
    border-bottom: 1.2pt solid #222222;
}}
.meta-table td {{
    padding: 6px 8px;
    border-bottom: 0.5pt solid #dddddd;
}}
.meta-table tr:last-child td {{
    border-bottom: none;
}}
.meta-table td:first-child {{
    font-family: "Calibri", "Segoe UI", Arial, sans-serif;
    font-weight: 700;
    width: 30%;
    color: #222222;
}}
.toc-box {{
    margin-top: 24px;
}}
.toc-list {{
    list-style: none;
    margin: 6px 0 0 0;
    padding: 0;
    font-size: 9.6pt;
    columns: 2;
    column-gap: 24px;
}}
.toc-list li {{
    margin-bottom: 4px;
}}

/* Booktabs-style Data Tables */
table.booktabs {{
    width: 100%;
    border-collapse: collapse;
    margin: 0.65em 0 1.05em 0;
    font-size: 9.1pt;
    border-top: 1.4pt solid #111111;
    border-bottom: 1.4pt solid #111111;
    page-break-inside: avoid;
}}
table.booktabs th {{
    font-family: "Calibri", "Segoe UI", Arial, sans-serif;
    font-weight: 700;
    text-align: left;
    padding: 6px 8px;
    border-bottom: 0.9pt solid #222222;
    color: #111111;
    background: #ffffff;
}}
table.booktabs th.num,
table.booktabs td.num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
}}
table.booktabs td {{
    padding: 5px 8px;
    border-bottom: 0.4pt solid #e5e5e5;
}}
table.booktabs tr:last-child td {{
    border-bottom: none;
}}
table.booktabs tr.highlight-row td {{
    font-weight: 700;
    background: #f9f9f9;
}}

.grid-2 {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    align-items: start;
}}

/* Figures */
.figure-block {{
    margin: 0.9em 0 1.2em 0;
    text-align: center;
    page-break-inside: avoid;
}}
.figure-block img {{
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
    border: 0.5pt solid #dddddd;
}}
.figure-block figcaption {{
    margin-top: 6px;
    font-size: 8.9pt;
    color: #333333;
    text-align: left;
    padding: 0 4px;
}}

/* Code Appendix */
.page-break {{
    page-break-before: always;
}}
.listing-block {{
    margin-bottom: 14px;
}}
.listing-caption {{
    font-family: "Calibri", "Segoe UI", Arial, sans-serif;
    font-size: 9.3pt;
    font-weight: 700;
    color: #111111;
    border-bottom: 0.8pt solid #444444;
    padding-bottom: 3px;
    margin-bottom: 4px;
    page-break-after: avoid;
}}
.highlight {{
    margin: 0;
    padding: 6px 8px;
    background: #fafafa !important;
    border: 0.5pt solid #dcdcdc;
    font-size: 7.4pt;
    line-height: 1.35;
}}
.highlight pre {{
    margin: 0;
    white-space: pre-wrap;
    word-break: break-word;
    font-family: Consolas, "Courier New", monospace;
}}
{pygments_css}
</style>
</head>
<body>

<!-- ==================== TITLE PAGE ==================== -->
<div class="title-page">
    <div class="institution-line">L&amp;T EduTech &mdash; Machine Learning Project Submission</div>
    <hr class="title-rule-top" />
    <h1 class="report-title">Project-3: Predicting House Prices Based on Features</h1>
    <p class="report-subtitle">
        Data Cleaning, Exploratory Analysis, Decision Tree Regression, and Interactive Deployment on the Ames Housing Dataset
    </p>
    <hr class="title-rule-bottom" />

    <div class="abstract-box">
        <h3>Abstract</h3>
        <p>
            This report documents the design, implementation, and evaluation of a regression model for
            estimating residential house prices from property attributes including living-area square
            footage, basement area, bedroom count, neighborhood, construction year, and overall build
            quality. Using the Ames Housing dataset ({data_sum['rows']:,} transactions, {data_sum['columns']} attributes),
            we impute structural missing values, remove two documented partial-sale anomalies, engineer six
            domain features, and encode ordinal and nominal variables inside a leak-free
            <code>scikit-learn</code> pipeline. A hyperparameter-tuned <code>DecisionTreeRegressor</code>
            (depth {tuned['tree_depth']}, {tuned['leaf_count']} leaves) reduces overfitting relative to an
            unconstrained tree (depth {base['tree_depth']}, {base['leaf_count']:,} leaves) and achieves
            a 5-fold cross-validation <em>R</em><sup>2</sup> of {tuned['cv_5fold_r2_mean']:.4f} and a held-out
            test <em>R</em><sup>2</sup> of {tuned['test']['r2']:.4f} (RMSE = ${tuned['test']['rmse']:,.0f},
            MAE = ${tuned['test']['mae']:,.0f}). The trained pipeline is deployed via an interactive
            Streamlit web interface and a command-line predictor.
        </p>
    </div>

    <table class="meta-table">
        <tr><td>Project</td><td>Project-3: Predicting House Prices Based on Features</td></tr>
        <tr><td>Submission Portal</td><td>L&amp;T EduTech Student Web Portal</td></tr>
        <tr><td>Dataset</td><td>Ames Housing / House Prices (CSV, {data_sum['rows']:,} rows &times; {data_sum['columns']} columns)</td></tr>
        <tr><td>Model Family</td><td>Decision Tree Regression (<code>sklearn.tree.DecisionTreeRegressor</code>)</td></tr>
        <tr><td>Software Environment</td><td>Python 3.12, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit</td></tr>
        <tr><td>Date</td><td>{today_str}</td></tr>
    </table>

    <div class="toc-box">
        <h3>Contents</h3>
        <ol class="toc-list">
            <li>Objective &amp; Problem Formulation</li>
            <li>Data Collection &amp; Profiling</li>
            <li>Data Cleaning &amp; Feature Engineering</li>
            <li>Exploratory Data Analysis</li>
            <li>Decision Tree Regression &amp; Pruning</li>
            <li>Model Evaluation &amp; Error Analysis</li>
            <li>Prediction System Deployment</li>
            <li>Conclusion &amp; Limitations</li>
            <li>Appendix: Complete Source Code</li>
        </ol>
    </div>
</div>

<!-- ==================== SECTION 1 ==================== -->
<h2>1. Objective &amp; Problem Formulation</h2>
<p>
    Residential property valuation depends on interacting structural, quality, and locational factors:
    floor area alone cannot price a home without knowing its neighborhood, construction era, and finish
    grade. The objective of Project-3 is to build a reproducible machine learning pipeline that predicts
    property sale price (<code>SalePrice</code> in USD) from tabular housing records using Decision Tree
    regression, evaluate generalization error on unseen test homes, and expose the trained model through
    a working prediction interface.
</p>

<!-- ==================== SECTION 2 ==================== -->
<h2>2. Data Collection &amp; Profiling</h2>
<p>
    The dataset was retrieved from OpenML (<code>house_prices</code>, matching the standard Ames Housing /
    Kaggle House Prices schema) via <code>src/collect_data.py</code> and stored locally in CSV format at
    <code>{html.escape(data_sum['csv_path'])}</code>. It records <strong>{data_sum['rows']:,} residential
    sales</strong> across <strong>{data_sum['columns']} columns</strong> ({data_sum['numeric_column_count']} numeric
    and {data_sum['categorical_column_count']} categorical features, including the <code>Id</code> key and
    <code>SalePrice</code> target).
</p>

<div class="grid-2">
    <div>
        <h3>Table 1: Summary of Target Variable (<code>SalePrice</code>)</h3>
        <table class="booktabs">
            <thead><tr><th>Statistic</th><th class="num">Value (USD)</th></tr></thead>
            <tbody>
                <tr><td>Count</td><td class="num">{target_stats['count']:,}</td></tr>
                <tr><td>Minimum</td><td class="num">${target_stats['min']:,.0f}</td></tr>
                <tr><td>25th Percentile (Q1)</td><td class="num">${target_stats['q25']:,.0f}</td></tr>
                <tr><td>Median (Q2)</td><td class="num">${target_stats['median']:,.0f}</td></tr>
                <tr><td>Mean</td><td class="num">${target_stats['mean']:,.0f}</td></tr>
                <tr><td>75th Percentile (Q3)</td><td class="num">${target_stats['q75']:,.0f}</td></tr>
                <tr><td>Maximum</td><td class="num">${target_stats['max']:,.0f}</td></tr>
                <tr><td>Standard Deviation</td><td class="num">${target_stats['std']:,.0f}</td></tr>
                <tr><td>Skewness</td><td class="num">{target_stats['skewness']:.4f}</td></tr>
            </tbody>
        </table>
    </div>
    <div>
        <h3>Table 2: Columns with Highest Missing Counts</h3>
        <table class="booktabs">
            <thead><tr><th>Column</th><th class="num">Missing</th><th class="num">Share</th></tr></thead>
            <tbody>
                {missing_rows_html}
            </tbody>
        </table>
    </div>
</div>

<!-- ==================== SECTION 3 ==================== -->
<h2>3. Data Cleaning &amp; Feature Engineering</h2>
<p>
    Raw data inspection showed {prep_sum['initial_missing_cells']:,} missing cells and zero exact duplicate
    rows. In the Ames Housing codebook, missing values in columns such as <code>PoolQC</code> (99.52%),
    <code>Alley</code> (93.77%), <code>Fence</code> (80.75%), <code>FireplaceQu</code> (47.26%),
    <code>Garage*</code>, and <code>Bsmt*</code> indicate that the property lacks that amenity rather than
    a recording failure. Preprocessing in <code>src/preprocess.py</code> addresses these systematically:
</p>
<ul>
    <li>Dropped the non-predictive <code>Id</code> identifier and cast <code>MSSubClass</code> to categorical strings so dwelling-type codes are not treated as continuous quantities.</li>
    <li>Imputed absent-amenity categorical columns with <code>"Absent"</code> (avoiding the literal string <code>"None"</code>, which <code>pandas.read_csv()</code> re-parses as <code>NaN</code> on reload) and absent-amenity numeric counts/areas with <code>0</code>.</li>
    <li>Imputed <code>LotFrontage</code> using each <code>Neighborhood</code>'s median frontage, and fitted median/mode imputers inside the <code>scikit-learn</code> <code>ColumnTransformer</code> for any remaining missing values (reducing missing cells to {prep_sum['final_missing_cells']}).</li>
    <li>Removed {prep_sum['outliers_removed']} documented partial-sale anomalies satisfying <code>{html.escape(prep_sum['outlier_rule'])}</code>, leaving {prep_sum['final_rows']:,} rows saved to <code>data/ames_housing_cleaned.csv</code>.</li>
    <li>Engineered six domain features inside <code>FeatureEngineer</code>: <code>TotalSF</code> (<code>GrLivArea + TotalBsmtSF</code>), <code>HouseAge</code>, <code>RemodAge</code>, <code>TotalBath</code> (full baths + 0.5&times;half baths), <code>HasGarage</code>, and <code>HasBasement</code>.</li>
    <li>Encoded {prep_sum['ordinal_feature_count']} ordered quality/condition scales using <code>OrdinalEncoder</code> (<code>Absent &lt; Po &lt; Fa &lt; TA &lt; Gd &lt; Ex</code>) and {prep_sum['nominal_feature_count']} nominal features using <code>OneHotEncoder(handle_unknown="ignore")</code>, yielding {prep_sum['encoded_feature_count']} encoded inputs.</li>
</ul>

<!-- ==================== SECTION 4 ==================== -->
<h2>4. Exploratory Data Analysis</h2>
<p>
    Figures 1&ndash;5 examine target skewness, feature distributions, bivariate scaling with price,
    neighborhood stratification, and linear correlation across the {eda_sum['rows_analyzed']:,} cleaned properties.
</p>

{_render_figure("01_price_distribution.png", f"Figure 1: Raw SalePrice distribution (left, skewness = {target_stats['skewness']:.2f}) and log1p-transformed distribution (right).", 315)}
{_render_figure("02_feature_histograms.png", "Figure 2: Distributions of GrLivArea, BedroomAbvGr, OverallQual, and YearBuilt.", 415)}

<p>
    As shown in Figure 1, <code>SalePrice</code> is right-skewed (mean ${target_stats['mean']:,.0f} vs. median
    ${target_stats['median']:,.0f}), driven by a small upper tail of custom homes above $350,000. Most homes
    in the sample have 3 bedrooms, an overall quality score between 5 and 7, and 1,000&ndash;2,000 sq ft of
    above-grade living space (Figure 2).
</p>

{_render_figure("03_scatter_relationships.png", "Figure 3: Scatter plots of living area, total square footage, basement area, and construction year against SalePrice.", 430)}

<p>
    Figure 3 confirms that combining above-grade living area with basement square footage into
    <code>TotalSF</code> raises Pearson correlation with <code>SalePrice</code> from <em>r</em> = 0.735
    (<code>GrLivArea</code>) to <em>r</em> = 0.829. At any given square footage, higher <code>OverallQual</code>
    ratings (lighter markers) command consistently higher prices, indicating an interaction between size
    and build quality that axis-aligned decision tree splits can capture naturally.
</p>

{_render_figure("04_location_and_bedrooms.png", "Figure 4: SalePrice distributions across Ames neighborhoods (left) and bedroom counts (right).", 405)}

<p>
    Location creates a clear price hierarchy (Figure 4, left): median prices in Northridge Heights
    (<code>NridgHt</code>, $315,000) and Northridge (<code>NoRidge</code>, $301,500) are more than three
    times higher than Meadow Village (<code>MeadowV</code>, $88,000). By contrast, bedroom count alone
    (Figure 4, right) is non-monotonic: 0-bedroom lofts or modern 2-bedroom townhomes frequently sell for
    more than older 5-bedroom houses, underscoring why bedrooms must be conditioned on quality and area.
</p>

{_render_figure("05_correlation_heatmap.png", "Figure 5: Pearson correlation heatmap for the top 13 numerical features correlated with SalePrice.", 430)}

<div class="grid-2">
    <div>
        <h3>Table 3: Top Correlations with <code>SalePrice</code></h3>
        <table class="booktabs">
            <thead><tr><th>Feature</th><th class="num">Pearson r</th></tr></thead>
            <tbody>{corr_rows_html}</tbody>
        </table>
    </div>
    <div>
        <h3>Table 4: Highest &amp; Lowest Priced Neighborhoods</h3>
        <table class="booktabs">
            <thead><tr><th>Neighborhood (Top 5)</th><th class="num">N</th><th class="num">Median</th><th class="num">Mean</th></tr></thead>
            <tbody>{top_nb_html}</tbody>
        </table>
        <table class="booktabs">
            <thead><tr><th>Neighborhood (Bottom 5)</th><th class="num">N</th><th class="num">Median</th><th class="num">Mean</th></tr></thead>
            <tbody>{bot_nb_html}</tbody>
        </table>
    </div>
</div>

<!-- ==================== SECTION 5 ==================== -->
<h2>5. Decision Tree Regression &amp; Hyperparameter Tuning</h2>
<p>
    The cleaned dataset was split 80/20 into {split_info['train_rows']:,} training records and
    {split_info['test_rows']:,} held-out test records (<code>random_state={split_info['random_state']}</code>).
    We trained a CART <code>DecisionTreeRegressor</code> (squared-error splitting criterion) under two
    configurations:
</p>
<ol>
    <li><strong>Unconstrained Baseline Tree:</strong> Grown without depth or leaf-size limits, producing depth {base['tree_depth']} and {base['leaf_count']:,} leaves across {split_info['train_rows']:,} training samples—nearly one leaf per house. It memorized the training split (<em>R</em><sup>2</sup> = {base['train']['r2']:.4f}) and exhibited higher cross-validation variance (5-fold CV <em>R</em><sup>2</sup> = {base['cv_5fold_r2_mean']:.4f} &plusmn; {base['cv_5fold_r2_std']:.4f}).</li>
    <li><strong>Cross-Validated Tuned Tree:</strong> Evaluated a parameter grid across <code>max_depth</code> &isin; {{5, 6, 7, 8, 10, 12}}, <code>min_samples_split</code> &isin; {{5, 10, 20}}, <code>min_samples_leaf</code> &isin; {{3, 5, 8, 12}}, and <code>ccp_alpha</code> &isin; {{0, 5000, 25000}} using 5-fold CV with fold-isolated preprocessing. The best configuration ({best_params_html}) reduced tree depth to <strong>{tuned['tree_depth']}</strong> and leaf count 14-fold to <strong>{tuned['leaf_count']}</strong>.</li>
</ol>

{_render_figure("06_tree_depth_tuning.png", "Figure 6: Train vs. 5-fold CV R² by max_depth (left) and generalization gap before and after pruning (right).", 345)}
{_render_figure("09_decision_tree_structure.png", "Figure 7: Top three split levels of the tuned Decision Tree Regressor.", 365)}

<p>
    Figure 6 (left) illustrates why pruning at <code>max_depth=8</code> works: training <em>R</em><sup>2</sup>
    climbs past 0.95 as depth increases beyond 10, while 5-fold CV <em>R</em><sup>2</sup> plateaus around
    0.80. Figure 7 shows that the root split partitions homes at <code>OverallQual &le; 8.0</code> (average
    $157,738 vs. $309,817), followed immediately by <code>TotalSF</code>, <code>KitchenQual</code>, and
    <code>HouseAge</code>.
</p>

<!-- ==================== SECTION 6 ==================== -->
<h2>6. Model Evaluation &amp; Error Analysis</h2>
<p>
    Table 5 summarizes <em>R</em><sup>2</sup>, Mean Squared Error (MSE), Root Mean Squared Error (RMSE),
    Mean Absolute Error (MAE), and Mean Absolute Percentage Error (MAPE) across splits.
</p>

<h3>Table 5: Regression Metrics Comparison</h3>
<table class="booktabs">
    <thead>
        <tr>
            <th>Model</th>
            <th>Evaluation Split</th>
            <th class="num">R²</th>
            <th class="num">MSE (USD²)</th>
            <th class="num">RMSE (USD)</th>
            <th class="num">MAE (USD)</th>
            <th class="num">MAPE</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>Baseline Decision Tree</td>
            <td>Train (80%)</td>
            <td class="num">{base['train']['r2']:.4f}</td>
            <td class="num">{base['train']['mse']:,.0f}</td>
            <td class="num">${base['train']['rmse']:,.0f}</td>
            <td class="num">${base['train']['mae']:,.0f}</td>
            <td class="num">{base['train']['mape_pct']:.2f}%</td>
        </tr>
        <tr>
            <td>Baseline Decision Tree</td>
            <td>5-Fold CV Mean</td>
            <td class="num">{base['cv_5fold_r2_mean']:.4f} &plusmn; {base['cv_5fold_r2_std']:.4f}</td>
            <td class="num">&mdash;</td>
            <td class="num">&mdash;</td>
            <td class="num">&mdash;</td>
            <td class="num">&mdash;</td>
        </tr>
        <tr>
            <td>Baseline Decision Tree</td>
            <td>Test (20%)</td>
            <td class="num">{base['test']['r2']:.4f}</td>
            <td class="num">{base['test']['mse']:,.0f}</td>
            <td class="num">${base['test']['rmse']:,.0f}</td>
            <td class="num">${base['test']['mae']:,.0f}</td>
            <td class="num">{base['test']['mape_pct']:.2f}%</td>
        </tr>
        <tr>
            <td>Tuned Decision Tree</td>
            <td>Train (80%)</td>
            <td class="num">{tuned['train']['r2']:.4f}</td>
            <td class="num">{tuned['train']['mse']:,.0f}</td>
            <td class="num">${tuned['train']['rmse']:,.0f}</td>
            <td class="num">${tuned['train']['mae']:,.0f}</td>
            <td class="num">{tuned['train']['mape_pct']:.2f}%</td>
        </tr>
        <tr>
            <td>Tuned Decision Tree</td>
            <td>5-Fold CV Mean</td>
            <td class="num">{tuned['cv_5fold_r2_mean']:.4f} &plusmn; {tuned['cv_5fold_r2_std']:.4f}</td>
            <td class="num">&mdash;</td>
            <td class="num">&mdash;</td>
            <td class="num">&mdash;</td>
            <td class="num">&mdash;</td>
        </tr>
        <tr class="highlight-row">
            <td>Tuned Decision Tree</td>
            <td>Test (20%)</td>
            <td class="num">{tuned['test']['r2']:.4f}</td>
            <td class="num">{tuned['test']['mse']:,.0f}</td>
            <td class="num">${tuned['test']['rmse']:,.0f}</td>
            <td class="num">${tuned['test']['mae']:,.0f}</td>
            <td class="num">{tuned['test']['mape_pct']:.2f}%</td>
        </tr>
    </tbody>
</table>

{_render_figure("07_actual_vs_predicted_and_residuals.png", "Figure 8: Held-out test set Actual vs. Predicted SalePrice (left) and Residuals vs. Predicted SalePrice (right).", 340)}

<p>
    On the held-out test set, pruning improved <em>R</em><sup>2</sup> from {base['test']['r2']:.4f} to
    <strong>{tuned['test']['r2']:.4f}</strong>, cut MAE by ${(base['test']['mae'] - tuned['test']['mae']):,.0f}
    (to ${tuned['test']['mae']:,.0f}), and lowered 5-fold CV standard deviation from 0.0510 to 0.0285.
    Residual diagnostics (Figure 8, right) show tight clustering around zero between $100k and $275k, with
    wider variance above $325k where fewer training examples exist and single-tree leaf means cannot
    extrapolate linearly.
</p>

<div class="grid-2">
    <div>
        {_render_figure("08_feature_importances.png", "Figure 9: Top 15 features ranked by variance-reduction importance.", 355)}
    </div>
    <div>
        <h3>Table 6: Top 10 Feature Importances</h3>
        <table class="booktabs">
            <thead><tr><th class="num">#</th><th>Feature</th><th class="num">Importance</th></tr></thead>
            <tbody>{imp_rows_html}</tbody>
        </table>
    </div>
</div>

<!-- ==================== SECTION 7 ==================== -->
<h2>7. Prediction System Deployment</h2>
<p>
    The fitted pipeline (<code>FeatureEngineer &rarr; ColumnTransformer &rarr; DecisionTreeRegressor</code>)
    is serialized to <code>models/house_price_pipeline.joblib</code> along with baseline defaults and per-leaf
    training price distributions (<code>models/feature_metadata.json</code>, <code>models/leaf_stats.json</code>).
    Two user-facing interfaces consume these artifacts:
</p>
<ul>
    <li><strong>Streamlit Web Application (<code>app.py</code>):</strong> Provides interactive sliders and selectors for living area, basement area, lot size, bedrooms, bathrooms, neighborhood, overall quality/condition, construction/remodel year, garage capacity, and kitchen/exterior finish. Alongside the point estimate, the interface displays the comparable leaf-node interquartile range (25th&ndash;75th percentile), neighborhood median benchmark, model evaluation charts, and a batch CSV upload/export tab.</li>
    <li><strong>Command-Line Interface (<code>predict.py</code>):</strong> Accepts property flags (e.g., <code>python predict.py --sqft 2100 --bedrooms 3 --bathrooms 2 --neighborhood CollgCr --quality 7</code>), JSON overrides, or batch CSV files. Tested sample output for a 2,100 sq ft home in College Creek predicted <strong>$167,044</strong> (Leaf #82, 67 comparable training homes, IQR $154,000&ndash;$180,000).</li>
</ul>

<!-- ==================== SECTION 8 ==================== -->
<h2>8. Conclusion &amp; Limitations</h2>
<p>
    Overall build quality (<code>OverallQual</code>, 50.0% importance) and combined living/basement area
    (<code>TotalSF</code>, 36.7% importance) account for nearly 87% of variance reduction in the tuned
    Decision Tree, followed by kitchen finish, building age, basement finish, and garage capacity.
    Pruning a single tree to depth 8 with at least 8 samples per leaf prevents memorization and reduces
    cross-validation error variance while keeping every decision rule human-auditable.
</p>
<p>
    Two practical limitations remain: (1) a single tree produces step-function predictions across discrete
    leaves rather than smooth continuous gradients, which causes larger errors on rare luxury properties;
    and (2) neighborhood dummies have lower tree-importance scores individually because 25 neighborhoods are
    one-hot split across separate columns, even though location strongly shifts baseline price. Future work
    can compare Random Forest or Gradient Boosted Trees against this interpretable baseline.
</p>

<!-- ==================== APPENDIX: SOURCE CODE ==================== -->
<div class="page-break"></div>
<h2>Appendix A: Complete Project Source Code</h2>
<p>All source modules, inference utilities, and the Streamlit deployment application are listed below.</p>
{code_sections_html}

</body>
</html>
"""


def find_browser() -> Path:
    for candidate in BROWSER_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge was found for HTML-to-PDF rendering.")


def generate_pdf() -> tuple[Path, int]:
    """Build HTML report and render PDF via headless browser."""
    import shutil
    import tempfile

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    html_content = build_html_report()
    HTML_PATH.write_text(html_content, encoding="utf-8")

    browser = find_browser()
    file_url = HTML_PATH.resolve().as_uri()
    with tempfile.TemporaryDirectory(prefix="chrome_pdf_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        tmp_profile = tmp_path / "profile"
        tmp_pdf = tmp_path / "rendered.pdf"
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            f"--user-data-dir={tmp_profile}",
            "--no-pdf-header-footer",
            "--print-to-pdf-no-header",
            f"--print-to-pdf={tmp_pdf}",
            file_url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not tmp_pdf.exists():
            raise RuntimeError(f"Headless PDF rendering failed (exit {res.returncode}): {res.stderr}")

        target_pdf = PDF_PATH
        try:
            shutil.move(str(tmp_pdf), str(target_pdf))
        except PermissionError:
            target_pdf = PROJECT_ROOT / "Project_3_House_Price_Prediction_Report_updated.pdf"
            shutil.copyfile(str(tmp_pdf), str(target_pdf))
            print(
                f"[Warning] {PDF_PATH.name} is open/locked in another program; "
                f"wrote updated PDF to {target_pdf.name}"
            )

    reader = PdfReader(str(target_pdf))
    return target_pdf, len(reader.pages)


if __name__ == "__main__":
    pdf_file, num_pages = generate_pdf()
    size_mb = pdf_file.stat().st_size / (1024 * 1024)
    print(f"Generated PDF report: {pdf_file} ({num_pages} pages, {size_mb:.2f} MB)")
