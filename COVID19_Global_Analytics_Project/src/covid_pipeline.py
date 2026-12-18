from pathlib import Path
import sqlite3
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, classification_report, confusion_matrix
)

OWID_ARCHIVE_URL = "https://covid.ourworldindata.org/data/owid-covid-data.csv"
OWID_CATALOG_URL = "https://catalog.ourworldindata.org/garden/covid/latest/compact/compact.csv"

NUMERIC_COLUMNS = [
    "total_cases", "new_cases", "new_cases_smoothed",
    "total_deaths", "new_deaths", "new_deaths_smoothed",
    "total_cases_per_million", "new_cases_per_million",
    "new_cases_smoothed_per_million", "total_deaths_per_million",
    "people_vaccinated_per_hundred",
    "people_fully_vaccinated_per_hundred",
    "total_vaccinations_per_hundred",
    "positive_rate", "tests_per_case", "icu_patients_per_million",
    "hosp_patients_per_million", "population", "population_density",
    "median_age", "aged_65_older", "life_expectancy"
]

def ensure_dirs(root):
    for folder in [
        "data/raw", "data/processed", "outputs/charts",
        "outputs/tableau", "models"
    ]:
        (root / folder).mkdir(parents=True, exist_ok=True)

def download_file(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=180)
    response.raise_for_status()
    destination.write_bytes(response.content)
    print(f"Downloaded: {destination} ({len(response.content):,} bytes)")
    return destination

def get_dataset(root):
    raw_path = root / "data/raw/owid_covid_data.csv"
    if raw_path.exists() and raw_path.stat().st_size > 100_000:
        print("Using existing dataset:", raw_path)
        return raw_path

    # Try the reproducible historical file first, then the current compact catalogue.
    errors = []
    for url in [OWID_ARCHIVE_URL, OWID_CATALOG_URL]:
        try:
            return download_file(url, raw_path)
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError(
        "Could not download the OWID dataset. Download the CSV manually from "
        "https://github.com/owid/covid-19-data or the OWID COVID documentation "
        "and save it as data/raw/owid_covid_data.csv.\n" + "\n".join(errors)
    )


def download_and_prepare_jhu(root):
    """Download JHU's archived global cumulative case/death time series.
    It is kept separate from OWID because definitions and reporting differ.
    """
    print("\nDownloading optional JHU historical comparison dataset...")
    base_url = (
        "https://raw.githubusercontent.com/CSSEGISandData/COVID-19/master/"
        "csse_covid_19_data/csse_covid_19_time_series/"
    )
    urls = {
        "confirmed": base_url + "time_series_covid19_confirmed_global.csv",
        "deaths": base_url + "time_series_covid19_deaths_global.csv",
    }
    frames = []
    try:
        for metric, url in urls.items():
            raw_path = root / f"data/raw/jhu_{metric}_global.csv"
            if not raw_path.exists() or raw_path.stat().st_size < 1000:
                download_file(url, raw_path)
            wide = pd.read_csv(raw_path)
            id_cols = [c for c in ["Province/State", "Country/Region", "Lat", "Long"] if c in wide.columns]
            date_cols = [c for c in wide.columns if c not in id_cols]
            long = wide.melt(
                id_vars=id_cols, value_vars=date_cols,
                var_name="date", value_name=metric
            )
            long["date"] = pd.to_datetime(long["date"], errors="coerce")
            long[metric] = pd.to_numeric(long[metric], errors="coerce")
            country = "Country/Region" if "Country/Region" in long.columns else id_cols[0]
            long = long.groupby([country, "date"], as_index=False)[metric].sum()
            long = long.rename(columns={country: "location"})
            frames.append(long)

        jhu = frames[0].merge(frames[1], on=["location", "date"], how="outer")
        jhu = jhu.sort_values(["location", "date"])
        jhu["new_cases"] = jhu.groupby("location")["confirmed"].diff()
        jhu["new_deaths"] = jhu.groupby("location")["deaths"].diff()
        jhu.to_csv(root / "data/processed/jhu_historical_country_daily.csv", index=False)
        jhu.to_csv(root / "outputs/tableau/jhu_historical_country_daily.csv", index=False)
        print("Saved JHU historical comparison data.")
        return jhu
    except Exception as exc:
        print("JHU download/preparation skipped:", exc)
        print("The main OWID analysis will continue.")
        return None

def load_and_clean(path, root):
    print("\n[1/6] Loading and cleaning data...")
    df = pd.read_csv(path, low_memory=False)
    required = {"location", "date"}
    if not required.issubset(df.columns):
        raise ValueError("Dataset schema is not the expected OWID COVID format. "
                         "Check the downloaded CSV and its documentation.")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "location"])
    df = df.drop_duplicates(subset=["location", "date"])
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Retain country/territory records; exclude OWID aggregates such as World and continents.
    if "iso_code" in df.columns:
        df = df[~df["iso_code"].astype(str).str.startswith("OWID_")].copy()

    df = df.sort_values(["location", "date"]).reset_index(drop=True)

    # Keep missing values as missing in the main dataset; create explicit analysis fields.
    if "new_cases" in df.columns:
        df["new_cases_nonnegative"] = df["new_cases"].clip(lower=0)
    elif "new_cases_smoothed" in df.columns:
        df["new_cases_nonnegative"] = df["new_cases_smoothed"].clip(lower=0)
    else:
        raise ValueError("No new_cases or new_cases_smoothed column found.")

    if "new_deaths" in df.columns:
        df["new_deaths_nonnegative"] = df["new_deaths"].clip(lower=0)

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.month_name()
    df["day_of_week"] = df["date"].dt.day_name()

    clean_path = root / "data/processed/covid_cleaned.csv"
    df.to_csv(clean_path, index=False)
    print(f"Cleaned rows: {len(df):,}; columns: {len(df.columns)}")
    print("Saved:", clean_path)
    return df

def country_latest_snapshot(df):
    numeric = [c for c in [
        "total_cases", "total_deaths", "total_cases_per_million",
        "total_deaths_per_million", "people_fully_vaccinated_per_hundred",
        "population", "population_density", "median_age"
    ] if c in df.columns]
    snap = (
        df.sort_values("date")
          .groupby("location", as_index=False)
          .tail(1)[["location", "date"] + numeric]
          .copy()
    )
    return snap

def create_eda(df, root):
    print("\n[2/6] Exploratory Data Analysis...")
    charts = root / "outputs/charts"
    tableau = root / "outputs/tableau"
    sns.set_theme(style="whitegrid")

    snapshot = country_latest_snapshot(df)
    snapshot.to_csv(tableau / "country_latest_snapshot.csv", index=False)

    if "total_cases" in snapshot.columns:
        top = snapshot.dropna(subset=["total_cases"]).nlargest(10, "total_cases")
        plt.figure(figsize=(11, 6))
        sns.barplot(data=top, x="total_cases", y="location")
        plt.title("Top 10 Countries by Reported Total COVID-19 Cases")
        plt.xlabel("Reported total cases")
        plt.ylabel("Country")
        plt.tight_layout()
        plt.savefig(charts / "top_10_cases.png", dpi=160)
        plt.close()

    if "total_deaths" in snapshot.columns:
        top = snapshot.dropna(subset=["total_deaths"]).nlargest(10, "total_deaths")
        plt.figure(figsize=(11, 6))
        sns.barplot(data=top, x="total_deaths", y="location")
        plt.title("Top 10 Countries by Reported Total COVID-19 Deaths")
        plt.xlabel("Reported total deaths")
        plt.ylabel("Country")
        plt.tight_layout()
        plt.savefig(charts / "top_10_deaths.png", dpi=160)
        plt.close()

    focus = ["India", "United States", "Brazil", "United Kingdom", "Germany"]
    available = df[df["location"].isin(focus)].copy()
    case_col = "new_cases_smoothed" if "new_cases_smoothed" in available.columns else "new_cases"
    if not available.empty and case_col in available.columns:
        plt.figure(figsize=(13, 6))
        for country, part in available.groupby("location"):
            plt.plot(part["date"], part[case_col], label=country, linewidth=1.2)
        plt.title("COVID-19 Reported New Cases – Selected Countries")
        plt.xlabel("Date")
        plt.ylabel(case_col.replace("_", " ").title())
        plt.legend()
        plt.tight_layout()
        plt.savefig(charts / "country_case_trends.png", dpi=160)
        plt.close()

    corr_cols = [c for c in [
        "new_cases_smoothed", "new_deaths_smoothed",
        "people_fully_vaccinated_per_hundred", "positive_rate",
        "icu_patients_per_million", "hosp_patients_per_million"
    ] if c in df.columns]
    if len(corr_cols) >= 2:
        corr = df[corr_cols].corr(numeric_only=True)
        plt.figure(figsize=(9, 7))
        sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Correlation Between Selected COVID-19 Indicators")
        plt.tight_layout()
        plt.savefig(charts / "correlation_heatmap.png", dpi=160)
        plt.close()

    # Monthly global trend table for Tableau.
    monthly_cols = [c for c in ["new_cases", "new_deaths"] if c in df.columns]
    monthly = (
        df.assign(month_start=df["date"].dt.to_period("M").dt.to_timestamp())
          .groupby("month_start", as_index=False)[monthly_cols]
          .sum(min_count=1)
    )
    monthly.to_csv(tableau / "global_monthly_trends.csv", index=False)

    # Country-date data for Tableau. Keep a useful set of fields only.
    wanted = [c for c in [
        "iso_code", "continent", "location", "date", "total_cases",
        "new_cases", "new_cases_smoothed", "total_deaths", "new_deaths",
        "people_vaccinated_per_hundred",
        "people_fully_vaccinated_per_hundred",
        "total_vaccinations_per_hundred", "population",
        "new_cases_per_million", "total_cases_per_million",
        "total_deaths_per_million", "positive_rate",
        "icu_patients_per_million", "hosp_patients_per_million"
    ] if c in df.columns]
    df[wanted].to_csv(tableau / "country_date_tableau.csv", index=False)

    # Descriptive statistics and data-quality report.
    stats = df.select_dtypes(include=np.number).describe().T
    stats.to_csv(root / "outputs/descriptive_statistics.csv")
    quality = pd.DataFrame({
        "column": df.columns,
        "missing_count": [df[c].isna().sum() for c in df.columns],
        "missing_percent": [df[c].isna().mean() * 100 for c in df.columns],
        "dtype": [str(df[c].dtype) for c in df.columns]
    })
    quality.to_csv(root / "outputs/data_quality_report.csv", index=False)

    # Outlier summary using IQR; flag rather than automatically deleting epidemiological peaks.
    outlier_rows = []
    for col in [c for c in ["new_cases", "new_deaths", "positive_rate"] if c in df.columns]:
        s = df[col].dropna()
        if len(s):
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            count = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
            outlier_rows.append({"column": col, "iqr_outlier_count": int(count)})
    pd.DataFrame(outlier_rows).to_csv(root / "outputs/outlier_summary.csv", index=False)

    print("EDA charts and Tableau CSV exports saved.")
    return snapshot

def build_country_series(df, country="India"):
    part = df[df["location"].str.casefold() == country.casefold()].copy()
    if part.empty:
        # Fallback to the country with the most observations.
        country = df["location"].value_counts().index[0]
        part = df[df["location"] == country].copy()
        print(f"Requested country unavailable; using {country}.")
    value_col = "new_cases_smoothed_per_million"
    if value_col not in part.columns or part[value_col].notna().sum() < 100:
        value_col = "new_cases_smoothed" if "new_cases_smoothed" in part.columns else "new_cases"
    part = part.sort_values("date").copy()
    part["target"] = pd.to_numeric(part[value_col], errors="coerce").clip(lower=0)
    part["lag_1"] = part["target"].shift(1)
    part["lag_7"] = part["target"].shift(7)
    part["lag_14"] = part["target"].shift(14)
    part["rolling_mean_7"] = part["target"].shift(1).rolling(7).mean()
    part["rolling_mean_14"] = part["target"].shift(1).rolling(14).mean()
    part["rolling_std_7"] = part["target"].shift(1).rolling(7).std()
    part["day_of_year"] = part["date"].dt.dayofyear
    part["month"] = part["date"].dt.month
    part["target_next_7day_avg"] = part["target"].shift(-1).rolling(7).mean().shift(-6)
    return part, country, value_col

def train_forecasting_models(df, root):
    print("\n[3/6] Training forecasting models...")
    part, country, value_col = build_country_series(df)
    features = [
        "lag_1", "lag_7", "lag_14", "rolling_mean_7",
        "rolling_mean_14", "rolling_std_7", "day_of_year", "month"
    ]
    model_data = part.dropna(subset=features + ["target"]).copy()
    if len(model_data) < 100:
        print("Not enough usable observations for forecasting; skipping.")
        return

    X = model_data[features]
    y = model_data["target"]
    split = int(len(model_data) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, max_depth=10, random_state=42, n_jobs=-1
        )
    }
    metrics = []
    best_model, best_name, best_mae = None, None, float("inf")
    predictions_out = model_data.iloc[split:][["date", "location"]].copy()

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = np.maximum(model.predict(X_test), 0)
        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)
        metrics.append({"model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
        predictions_out[name] = pred
        if mae < best_mae:
            best_model, best_name, best_mae = model, name, mae

    predictions_out["actual"] = y_test.values
    predictions_out.to_csv(root / "outputs/tableau/forecast_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(root / "outputs/forecast_model_metrics.csv", index=False)
    joblib.dump(best_model, root / "models/best_forecasting_model.joblib")

    plt.figure(figsize=(13, 6))
    plt.plot(predictions_out["date"], predictions_out["actual"], label="Actual", linewidth=1.5)
    plt.plot(predictions_out["date"], predictions_out[best_name], label=best_name, linewidth=1.2)
    plt.title(f"Actual vs Predicted COVID-19 Trend – {country}")
    plt.xlabel("Date")
    plt.ylabel(value_col.replace("_", " ").title())
    plt.legend()
    plt.tight_layout()
    plt.savefig(root / "outputs/charts/forecast_actual_vs_predicted.png", dpi=160)
    plt.close()
    print(f"Best forecasting model by MAE: {best_name}")

def train_trend_classifiers(df, root):
    print("\n[4/6] Training SVM and KNN trend classifiers...")
    part, country, _ = build_country_series(df)
    part["future_avg"] = part["target"].shift(-1).rolling(7).mean().shift(-6)
    part["trend_class"] = np.where(
        part["future_avg"] > part["rolling_mean_7"] * 1.10, "Increasing",
        np.where(part["future_avg"] < part["rolling_mean_7"] * 0.90,
                 "Decreasing", "Stable")
    )
    features = ["lag_1", "lag_7", "lag_14", "rolling_mean_7",
                "rolling_mean_14", "rolling_std_7", "day_of_year", "month"]
    data = part.dropna(subset=features + ["trend_class"]).copy()
    if len(data) < 100 or data["trend_class"].nunique() < 2:
        print("Not enough data/classes for classification; skipping.")
        return

    X, y = data[features], data["trend_class"]
    split = int(len(data) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    classifiers = {
        "SVM": SVC(kernel="rbf", class_weight="balanced"),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=120, random_state=42, class_weight="balanced"
        )
    }
    results = []
    for name, model in classifiers.items():
        if name == "Random Forest Classifier":
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
        else:
            model.fit(X_train_scaled, y_train)
            pred = model.predict(X_test_scaled)
        results.append({"model": name, "accuracy": accuracy_score(y_test, pred)})
        print(f"\n{name}\n", classification_report(y_test, pred, zero_division=0))
        labels = sorted(y.unique())
        cm = confusion_matrix(y_test, pred, labels=labels)
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(
            root / f"outputs/{name.lower().replace(' ', '_')}_confusion_matrix.csv"
        )
        joblib.dump(model, root / f"models/{name.lower().replace(' ', '_')}.joblib")

    pd.DataFrame(results).to_csv(root / "outputs/classification_metrics.csv", index=False)
    joblib.dump(scaler, root / "models/classification_scaler.joblib")

def cluster_countries(df, root):
    print("\n[5/6] Clustering countries using K-Means...")
    snapshot = country_latest_snapshot(df)
    wanted = [c for c in [
        "total_cases_per_million", "total_deaths_per_million",
        "people_fully_vaccinated_per_hundred", "population_density",
        "median_age"
    ] if c in snapshot.columns]
    if len(wanted) < 2:
        print("Not enough indicators for clustering; skipping.")
        return
    cluster_data = snapshot[["location"] + wanted].copy()
    # Median imputation avoids discarding every country with one missing indicator.
    for col in wanted:
        cluster_data[col] = cluster_data[col].fillna(cluster_data[col].median())
    cluster_data = cluster_data.replace([np.inf, -np.inf], np.nan).dropna()
    if len(cluster_data) < 10:
        print("Not enough countries for clustering; skipping.")
        return
    scaler = StandardScaler()
    scaled = scaler.fit_transform(cluster_data[wanted])
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster_data["cluster"] = kmeans.fit_predict(scaled)
    cluster_data.to_csv(root / "outputs/tableau/country_clusters.csv", index=False)
    joblib.dump(scaler, root / "models/kmeans_scaler.joblib")
    joblib.dump(kmeans, root / "models/kmeans_countries.joblib")

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=cluster_data, x=wanted[0], y=wanted[1],
        hue="cluster", palette="Set2"
    )
    plt.title("Country Clusters Based on COVID-19 Indicators")
    plt.tight_layout()
    plt.savefig(root / "outputs/charts/country_clusters.png", dpi=160)
    plt.close()

def export_sqlite(df, root):
    print("\n[6/6] Exporting data to SQLite...")
    db_path = root / "data/processed/covid_analytics.db"
    selected = [c for c in [
        "iso_code", "continent", "location", "date", "total_cases",
        "new_cases", "total_deaths", "new_deaths",
        "people_fully_vaccinated_per_hundred", "population"
    ] if c in df.columns]
    with sqlite3.connect(db_path) as conn:
        df[selected].to_sql("covid_records", conn, if_exists="replace", index=False)
    print("SQLite database saved:", db_path)

def run_all(root):
    ensure_dirs(root)
    raw = get_dataset(root)
    df = load_and_clean(raw, root)
    download_and_prepare_jhu(root)
    create_eda(df, root)
    train_forecasting_models(df, root)
    train_trend_classifiers(df, root)
    cluster_countries(df, root)
    export_sqlite(df, root)
    print("\nPROJECT PIPELINE COMPLETE.")
    print("Check outputs/charts, outputs/tableau, outputs/*.csv, models/, and data/processed/.")
