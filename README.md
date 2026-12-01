# Project-3: Predicting House Prices Based on Features

End-to-end machine learning project to predict residential house prices using **Decision Tree Regression**, built for the **L&T EduTech** curriculum.

## Project Structure

```
lnt-project/
├── data/
│   ├── ames_housing.csv            # Raw Ames Housing / Kaggle House Prices dataset
│   └── ames_housing_cleaned.csv    # Cleaned dataset with engineered features
├── src/
│   ├── collect_data.py             # Step 1: Dataset download & profiling
│   ├── preprocess.py               # Step 2: Cleaning, imputation, encoding, feature engineering
│   ├── eda.py                      # Step 3: Exploratory Data Analysis & charts
│   └── train_and_evaluate.py       # Steps 4 & 5: Decision Tree training, tuning & evaluation
├── models/
│   ├── house_price_pipeline.joblib # Trained sklearn Pipeline (engineering + encoding + tree)
│   ├── feature_metadata.json       # Baseline defaults & neighborhood reference stats
│   └── leaf_stats.json             # Training price distributions per tree leaf node
├── outputs/
│   ├── figures/                    # 300 DPI EDA & model evaluation charts
│   ├── data_summary.json
│   ├── preprocessing_summary.json
│   ├── eda_summary.json
│   └── metrics.json
├── report/
│   └── generate_report.py          # Final PDF report generator (Chrome headless -> PDF)
├── tests/
│   └── test_pipeline.py            # Automated pytest verification suite
├── app.py                          # Step 6: Interactive Streamlit web application
├── predict.py                      # Step 6: CLI & shared inference module
└── Project_3_House_Price_Prediction_Report.pdf
```

## Quick Start

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Run pipeline end-to-end
python -m src.collect_data
python -m src.preprocess
python -m src.eda
python -m src.train_and_evaluate

# 3. Run automated tests
pytest -v

# 4. Launch interactive web app
streamlit run app.py

# 5. CLI single prediction
python predict.py --sqft 2000 --bedrooms 3 --bathrooms 2 --neighborhood CollgCr --quality 7 --year-built 2005

# 6. Regenerate submission PDF report
python -m report.generate_report
```
