# COVID-19 Global Analytics and Prediction System

A student data analytics project using historical COVID-19 data. It covers data import, Python data structures, NumPy, Pandas, data wrangling, EDA, supervised learning, unsupervised learning, model evaluation, visualizations, SQLite export, and Tableau dashboard preparation.

## 1. Dataset sources

### Primary: Our World in Data (OWID)
- Historical CSV: https://covid.ourworldindata.org/data/owid-covid-data.csv
- Dataset repository: https://github.com/owid/covid-19-data
- Documentation and current catalogue: https://docs.owid.io/projects/etl/api/covid/

The historical GitHub-hosted file was last updated on 19 August 2024. OWID now directs users to its newer data catalogue for updated data. The download script first tries the historical CSV and then the compact catalogue URL. If the catalogue schema changes, download a compatible historical CSV and save it to `data/raw/owid_covid_data.csv`.

### Secondary: Johns Hopkins University CSSE
- Repository: https://github.com/CSSEGISandData/COVID-19

JHU's global reporting archive ended on 10 March 2023. It is an optional historical cross-check. Do not directly append it to OWID without reconciling dates, geographic definitions, reporting methods, and duplicate records.

## 2. What the project does

1. Downloads the OWID dataset.
2. Loads CSV data with Pandas and converts dates/numeric columns.
3. Removes duplicate country-date records and prepares analysis fields.
4. Produces missing-value, descriptive-statistics and outlier reports.
5. Performs country comparisons, time trends and correlation analysis.
6. Trains Linear Regression, Decision Tree and Random Forest models to estimate the next day's smoothed reported case rate for a selected country (India by default).
7. Trains SVM, KNN and Random Forest classifiers to classify the following week's trend as increasing, stable or decreasing.
8. Uses K-Means to group countries by selected COVID-19 indicators.
9. Exports CSV files for Tableau and a SQLite database.

**Important:** Models are educational demonstrations of historical reported-data patterns, not epidemiological forecasts or medical advice. Reporting changes, testing rates, under-reporting, policy changes, variants and missing observations affect interpretation. Forecast performance must be evaluated on the held-out later time period.

## 3. Setup

Install Python 3.10 or later. Open a terminal in this project folder:

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install libraries:
```bash
pip install -r requirements.txt
```

Run:
```bash
python run_project.py
```

The first run downloads the dataset. An internet connection is required. If automatic download fails, download the OWID historical CSV manually and save it as `data/raw/owid_covid_data.csv`, then run again.

## 4. Main output files

- `data/processed/covid_cleaned.csv` – cleaned dataset
- `data/processed/covid_analytics.db` – SQLite database
- `outputs/data_quality_report.csv` – missing values and data types
- `outputs/descriptive_statistics.csv` – numerical summary
- `outputs/outlier_summary.csv` – IQR outlier counts
- `outputs/forecast_model_metrics.csv` – regression evaluation
- `outputs/classification_metrics.csv` – classification accuracy
- `outputs/tableau/country_date_tableau.csv` – country/date dashboard source
- `outputs/tableau/country_latest_snapshot.csv` – latest available country observations
- `outputs/tableau/global_monthly_trends.csv` – monthly totals
- `outputs/tableau/forecast_predictions.csv` – actual vs predicted values
- `outputs/tableau/country_clusters.csv` – K-Means country groups\n- `outputs/tableau/jhu_historical_country_daily.csv` – separate JHU historical comparison data
- `outputs/charts/` – generated PNG charts
- `models/` – saved trained models

## 5. Tableau dashboard plan

Connect Tableau Public/Desktop to the CSV files in `outputs/tableau/`.

### Dashboard 1 – Global Overview
- KPI cards: reported cases, reported deaths, fully vaccinated percentage (label the date and metric carefully)
- Line chart: monthly new cases and deaths
- Map: country-wise cases per million
- Filters: date, continent and country

### Dashboard 2 – Country Comparison
- Bar chart: top countries by total reported cases
- Bar chart: deaths per million
- Line chart: selected countries over time
- Vaccination coverage comparison

### Dashboard 3 – Vaccination and Healthcare
- Vaccination coverage over time
- Hospital/ICU patient trends where available
- Scatter plot: vaccination coverage vs reported outcome indicators
- Include a note that correlation does not establish causation

### Dashboard 4 – Machine Learning
- Actual vs predicted trend
- Model comparison by MAE/RMSE/R²
- Country cluster chart
- Classification accuracy

Use Tableau filters, parameter controls, calculated fields and drill-downs. Use the actual field names in each exported CSV.

## 6. Syllabus mapping

| Module | Project implementation |
|---|---|
| M1 – Introduction | Analytics lifecycle, data collection, data quality, decision-making |
| M2 – Python | Variables, lists/dictionaries, loops, functions, file handling, exceptions |
| M3 – Python for Data Science | CSV import/export, Pandas, NumPy, SQLite |
| M4 – Data Wrangling | Missing values, duplicates, type conversion, outlier detection, standardization |
| M5 – EDA and ML | Descriptive statistics, correlation, regression, decision trees, random forest, SVM, KNN, K-Means, evaluation |
| M6 – Visualization and Tableau | Matplotlib, Seaborn, Tableau-ready exports, dashboard and filters |

## 7. Methodology and limitations

- Use the data dictionary to understand each metric and its source.
- Missing values are not automatically equivalent to zero. The pipeline keeps missing values in the main cleaned dataset and uses median imputation only for country clustering.
- Negative daily corrections are clipped only in the model target helper; the original reported values remain in the cleaned dataset.
- Outliers are flagged, not automatically deleted, because unusual peaks can be real reporting events.
- Time-based model evaluation uses chronological train/test splitting to reduce future-data leakage.
- Country comparisons should use per-million metrics when population size differs.
- Vaccination and outcome associations should not be described as proof of causation.
- This is not a real-time surveillance or clinical decision system.

## 8. Suggested final report chapters

1. Introduction
2. Problem Statement
3. Objectives
4. Dataset Description and Sources
5. Tools and Technologies
6. Methodology / System Architecture
7. Data Cleaning and Preprocessing
8. Exploratory Data Analysis
9. Machine Learning Models
10. Results and Evaluation
11. Tableau Dashboard
12. Limitations and Ethical Considerations
13. Conclusion and Future Scope
14. References

## 9. Suggested project team tasks

- Member 1: Dataset research, collection and data cleaning
- Member 2: EDA, statistics and Python visualizations
- Member 3: Machine Learning and model evaluation
- Member 4: Tableau dashboard, report and presentation

For smaller teams, combine roles.

## 10. References

- Our World in Data COVID-19 dataset and documentation: https://docs.owid.io/projects/etl/api/covid/
- OWID historical repository: https://github.com/owid/covid-19-data
- Johns Hopkins CSSE historical repository: https://github.com/CSSEGISandData/COVID-19
- Pandas: https://pandas.pydata.org/docs/
- Scikit-learn: https://scikit-learn.org/stable/
- Tableau learning: https://www.tableau.com/learn

## Streamlit interactive application

This project also includes `app.py`, a multi-page Streamlit dashboard. Run it with:

```bash
streamlit run app.py
```

The app supports an OWID CSV upload or a local file at `data/raw/owid_covid_data.csv`. It includes global overview, country comparison, vaccination/healthcare, data quality and EDA, regression forecasting, SVM/KNN trend classification, K-Means clustering, and Tableau/SQLite exports.

For a quick Windows launch, double-click `streamlit_run.bat`. On macOS/Linux, run `./streamlit_run.sh`.
