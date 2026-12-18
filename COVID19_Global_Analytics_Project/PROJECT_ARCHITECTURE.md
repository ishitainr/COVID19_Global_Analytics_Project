# Project Architecture and Module Mapping

```text
Public OWID COVID-19 CSV
        |
        v
Data import (CSV / upload / local file)
        |
        v
Data validation and preprocessing
  - parse dates and numeric fields
  - remove duplicate country-date records
  - preserve missing values
  - identify outliers (do not blindly delete)
        |
        +-------------------------+
        |                         |
        v                         v
Exploratory analysis         Feature engineering
  - descriptive stats          - lags and rolling averages
  - trend analysis             - date features
  - correlation                - per-million metrics
  - SciPy distribution stats        |
        |                         v
        |                    Machine Learning
        |                    - Linear Regression
        |                    - Decision Tree / Random Forest
        |                    - SVM / KNN trend classification
        |                    - K-Means clustering
        |                    - time-aware evaluation
        |                    - permutation importance (XAI)
        |                         |
        +-------------+-----------+
                      v
             Interactive Streamlit UI
                      |
           +----------+-----------+
           |          |           |
           v          v           v
        Charts     SQLite     Tableau CSV exports
```

## Syllabus checklist

| Module | Topics represented in this project |
|---|---|
| M1 | Analytics lifecycle, descriptive/diagnostic/predictive analysis, data quality, data-driven decisions |
| M2 | Variables, operators, conditions, loops, functions, primitive and non-primitive data structures, indexing/slicing, exceptions, files, comprehensions, lambda |
| M3 | CSV import/export, Pandas Series/DataFrames, selection, filtering, sorting, aggregation, date-time, NumPy, database access with SQLite |
| M4 | Missing-value profiling, duplicate detection/removal, data types, scaling/normalization, outlier detection, data validation and transformation |
| M5 | EDA, descriptive statistics, correlation, feature engineering, train/test split, regression, decision trees, random forest, SVM, KNN, K-Means, MAE/RMSE/R²/accuracy, time-series cross-validation, permutation importance |
| M6 | Plotly interactive visuals, Matplotlib/Seaborn companion pipeline, Tableau-ready datasets, dashboard filters, trend lines, clustering and optional TabPy setup |

## Concepts not fully automated

Big-data infrastructure, real-time streaming, ggplot, Tableau GPT, motion charts, bump charts and production TabPy deployment are not required for this historical dataset prototype. They can be discussed as future scope or demonstrated separately if the instructor explicitly requires them.
