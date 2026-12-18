# Start Here – COVID-19 Analytics App

## Run the interactive dashboard

1. Install Python 3.10+.
2. Open this folder in VS Code.
3. Open Terminal and run:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On macOS/Linux, activate with `source .venv/bin/activate`.

## Add the dataset

Download the OWID CSV from:
https://covid.ourworldindata.org/data/owid-covid-data.csv

Save it as:
`data/raw/owid_covid_data.csv`

Or upload the CSV through the dashboard's left sidebar. OWID notes that the GitHub-hosted historical dataset stopped updating on 19 August 2024; newer data is available through the OWID data catalogue and documentation.

## App pages

- Overview
- Country Comparison
- Vaccination & Healthcare
- Data Wrangling & EDA
- Machine Learning
- Country Clustering
- Tableau & Exports
- About & Syllabus

## Important

This is an educational project using reported historical indicators. It is not a clinical tool or an official epidemiological forecasting system. Preserve missing values as missing; do not assume they are zero. Do not interpret correlations as causation.
