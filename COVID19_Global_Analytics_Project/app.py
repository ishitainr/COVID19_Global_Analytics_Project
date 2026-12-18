from pathlib import Path
import io, sqlite3, warnings, requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, classification_report
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

st.set_page_config(page_title="COVID-19 Global Analytics", page_icon="🦠", layout="wide")
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "owid_covid_data.csv"
OWID_URL = "https://covid.ourworldindata.org/data/owid-covid-data.csv"

st.markdown("""<style>
.block-container{padding-top:1.6rem;padding-bottom:2rem}
[data-testid="stMetric"]{background:#f4f7fb;padding:14px 16px;border-radius:12px;border:1px solid #e6ebf2}
.small-note{color:#64748b;font-size:0.88rem}
</style>""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_csv_bytes(data: bytes):
    return pd.read_csv(io.BytesIO(data), low_memory=False)

@st.cache_data(show_spinner=False)
def load_local(path: str, modified: float):
    return pd.read_csv(path, low_memory=False)

def prepare_data(raw):
    df = raw.copy()
    if not {"location", "date"}.issubset(df.columns):
        raise ValueError("This does not look like the OWID COVID-19 dataset: location/date columns are required.")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["location", "date"]).drop_duplicates(["location", "date"])
    if "iso_code" in df:
        df = df[~df["iso_code"].astype(str).str.startswith("OWID_")]
    for c in df.columns:
        if c not in ["location", "continent", "iso_code", "date"]:
            df[c] = pd.to_numeric(df[c], errors="ignore")
    df = df.sort_values(["location", "date"]).reset_index(drop=True)
    df["year"] = df.date.dt.year
    df["month"] = df.date.dt.month
    df["month_start"] = df.date.dt.to_period("M").dt.to_timestamp()
    return df

def latest_country_rows(df):
    return df.sort_values("date").groupby("location", as_index=False).tail(1)

def safe_sum(df, col):
    return float(df[col].sum(min_count=1)) if col in df else np.nan

def make_download(df, name):
    return df.to_csv(index=False).encode("utf-8")

with st.sidebar:
    st.title("🦠 COVID-19 Analytics")
    st.caption("Global trends • Healthcare • ML • Tableau")
    uploaded = st.file_uploader("Upload OWID CSV", type=["csv"])
    st.divider()
    st.markdown("**Dataset source**")
    st.link_button("Our World in Data dataset", "https://github.com/owid/covid-19-data", use_container_width=True)
    st.link_button("Dataset documentation", "https://docs.owid.io/projects/etl/api/covid/", use_container_width=True)
    if st.button("Download historical OWID CSV", use_container_width=True):
        try:
            with st.spinner("Downloading the historical OWID dataset..."):
                response = requests.get(OWID_URL, timeout=180)
                response.raise_for_status()
                DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
                DATA_PATH.write_bytes(response.content)
            st.success("Dataset downloaded. Refresh the app to load it.")
        except Exception as exc:
            st.error(f"Download failed: {exc}. You can still upload the CSV manually.")

try:
    if uploaded is not None:
        raw = load_csv_bytes(uploaded.getvalue())
        source_label = f"Uploaded file: {uploaded.name}"
    elif DATA_PATH.exists() and DATA_PATH.stat().st_size > 100_000:
        raw = load_local(str(DATA_PATH), DATA_PATH.stat().st_mtime)
        source_label = "Local OWID CSV"
    else:
        st.title("COVID-19 Global Analytics and Prediction System")
        st.markdown("Explore pandemic trends, compare countries, study vaccination and healthcare indicators, and run educational ML models.")
        st.info("To begin, download the OWID CSV and place it at `data/raw/owid_covid_data.csv`, or upload it using the sidebar.")
        st.markdown(f"**Direct CSV:** [{OWID_URL}]({OWID_URL})")
        st.markdown("The OWID GitHub repository was archived in 2026 and its historical CSV was last updated on 19 August 2024. The OWID data catalogue is the source for newer data.")
        st.stop()
    df = prepare_data(raw)
except Exception as e:
    st.error(f"Could not load the dataset: {e}")
    st.stop()

st.title("COVID-19 Global Analytics and Prediction System")
st.caption(f"Data source: {source_label} · {len(df):,} country-date records · {df.date.min():%d %b %Y} to {df.date.max():%d %b %Y}")
st.warning("Reported COVID-19 data is affected by changes in testing, reporting frequency and definitions. This is an educational historical analysis, not a live surveillance or medical decision tool.")

# Global filters
countries = sorted(df.location.dropna().unique().tolist())
continents = sorted(df.continent.dropna().unique().tolist()) if "continent" in df else []
with st.sidebar:
    st.subheader("Filters")
    selected_continents = st.multiselect("Continent", continents, default=continents)
    date_min, date_max = df.date.min().date(), df.date.max().date()
    date_range = st.date_input("Date range", value=(date_min, date_max), min_value=date_min, max_value=date_max)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start_date, end_date = pd.Timestamp(date_min), pd.Timestamp(date_max)
    chosen_countries = st.multiselect("Countries for comparison", countries, default=[x for x in ["India", "United States", "Brazil", "United Kingdom"] if x in countries])

filtered = df[(df.date >= start_date) & (df.date <= end_date)].copy()
if selected_continents and "continent" in filtered:
    filtered = filtered[filtered.continent.isin(selected_continents)]

pages = ["Overview", "Country Comparison", "Vaccination & Healthcare", "Data Wrangling & EDA", "Machine Learning", "Country Clustering", "Tableau & Exports", "About & Syllabus"]
page = st.sidebar.radio("Navigate", pages)

if page == "Overview":
    st.subheader("Global pandemic overview")
    snap = latest_country_rows(filtered)
    a,b,c,d = st.columns(4)
    a.metric("Reported cases", f"{safe_sum(snap,'total_cases'):,.0f}" if "total_cases" in snap else "N/A")
    b.metric("Reported deaths", f"{safe_sum(snap,'total_deaths'):,.0f}" if "total_deaths" in snap else "N/A")
    vax = snap.people_fully_vaccinated_per_hundred.median() if "people_fully_vaccinated_per_hundred" in snap else np.nan
    c.metric("Median fully vaccinated", f"{vax:.1f}%" if pd.notna(vax) else "N/A")
    d.metric("Countries represented", f"{snap.location.nunique():,}")
    st.caption("Totals use each country's latest available observation inside the selected date range. The observation dates may differ by country.")
    if "new_cases" in filtered:
        monthly = filtered.groupby("month_start", as_index=False).new_cases.sum(min_count=1)
        fig = px.area(monthly, x="month_start", y="new_cases", title="Reported new cases by month (selected locations)", labels={"month_start":"Month","new_cases":"Reported new cases"})
        st.plotly_chart(fig, use_container_width=True)
    col1,col2 = st.columns(2)
    if "total_cases_per_million" in snap:
        top = snap.nlargest(15,"total_cases_per_million")
        col1.plotly_chart(px.bar(top.sort_values("total_cases_per_million"),x="total_cases_per_million",y="location",orientation="h",title="Top countries: cumulative cases per million"),use_container_width=True)
    if "total_deaths_per_million" in snap:
        topd = snap.nlargest(15,"total_deaths_per_million")
        col2.plotly_chart(px.bar(topd.sort_values("total_deaths_per_million"),x="total_deaths_per_million",y="location",orientation="h",title="Top countries: cumulative deaths per million"),use_container_width=True)
    if "location" in snap and "total_cases_per_million" in snap:
        st.plotly_chart(px.choropleth(snap, locations="iso_code", color="total_cases_per_million", hover_name="location", title="Reported cumulative cases per million", color_continuous_scale="Blues"), use_container_width=True)

elif page == "Country Comparison":
    st.subheader("Compare pandemic trends across countries")
    compare = chosen_countries or countries[:4]
    subset = filtered[filtered.location.isin(compare)]
    metric = st.selectbox("Metric", [c for c in ["new_cases_smoothed_per_million","new_cases_per_million","new_cases_smoothed","new_cases","new_deaths_smoothed","total_cases_per_million","total_deaths_per_million"] if c in subset.columns])
    st.plotly_chart(px.line(subset, x="date", y=metric, color="location", title=f"{metric.replace('_',' ').title()} over time"), use_container_width=True)
    latest = latest_country_rows(subset)
    show = [c for c in ["location","date","total_cases","total_deaths","total_cases_per_million","total_deaths_per_million","people_fully_vaccinated_per_hundred"] if c in latest]
    st.dataframe(latest[show].sort_values("location"), use_container_width=True, hide_index=True)

elif page == "Vaccination & Healthcare":
    st.subheader("Vaccination and healthcare indicators")
    compare = chosen_countries or countries[:5]
    subset = filtered[filtered.location.isin(compare)]
    vcol = "people_fully_vaccinated_per_hundred"
    if vcol in subset:
        st.plotly_chart(px.line(subset, x="date", y=vcol, color="location", title="Population fully vaccinated (%)"), use_container_width=True)
    hc = [c for c in ["icu_patients_per_million","hosp_patients_per_million"] if c in subset]
    if hc:
        hc_metric = st.selectbox("Healthcare indicator", hc)
        st.plotly_chart(px.line(subset, x="date", y=hc_metric, color="location", title=hc_metric.replace("_"," ").title()), use_container_width=True)
    else:
        st.info("Hospitalization/ICU indicators are not present in the selected file or reporting period.")
    if vcol in subset and "new_deaths_smoothed_per_million" in subset:
        scatter = subset.dropna(subset=[vcol,"new_deaths_smoothed_per_million"])
        st.plotly_chart(px.scatter(scatter, x=vcol, y="new_deaths_smoothed_per_million", color="location", hover_data=["date"], title="Vaccination coverage vs reported new deaths per million"), use_container_width=True)
        st.caption("This is an observational association. It does not establish that vaccination caused a change in deaths; age, variants, prior immunity, reporting and timing also matter.")

elif page == "Data Wrangling & EDA":
    st.subheader("Data quality, preprocessing and exploratory analysis")
    q1,q2,q3 = st.columns(3)
    q1.metric("Rows after deduplication", f"{len(df):,}")
    q2.metric("Duplicate country-date rows", f"{raw.duplicated(['location','date']).sum():,}" if {'location','date'}.issubset(raw.columns) else "N/A")
    q3.metric("Columns", f"{df.shape[1]:,}")
    missing = pd.DataFrame({"column":df.columns,"missing_count":df.isna().sum().values,"missing_percent":(df.isna().mean().values*100).round(2)})
    st.markdown("**Missing-value report**")
    st.dataframe(missing.sort_values("missing_percent",ascending=False).head(25),use_container_width=True,hide_index=True)
    numeric = filtered.select_dtypes(include=np.number)
    st.markdown("**Descriptive statistics**")
    st.dataframe(numeric.describe().T,use_container_width=True)
    if len(numeric.columns):
        stat_col = st.selectbox("SciPy distribution analysis", numeric.columns.tolist())
        sample = numeric[stat_col].dropna()
        if len(sample) > 2:
            st.write(f"Skewness: **{stats.skew(sample):.3f}** · Kurtosis: **{stats.kurtosis(sample):.3f}**")
    corr_cols = [c for c in ["new_cases_smoothed_per_million","new_deaths_smoothed_per_million","people_fully_vaccinated_per_hundred","positive_rate","icu_patients_per_million","hosp_patients_per_million"] if c in filtered]
    if len(corr_cols)>1:
        corr = filtered[corr_cols].corr()
        st.plotly_chart(px.imshow(corr,text_auto=".2f",color_continuous_scale="RdBu_r",title="Correlation matrix"),use_container_width=True)
    st.markdown("**Outlier review (IQR method)**")
    out_col = st.selectbox("Choose a variable",[c for c in ["new_cases","new_deaths","positive_rate"] if c in filtered])
    vals = filtered[out_col].dropna()
    if len(vals):
        q1v,q3v=vals.quantile([.25,.75]); iqr=q3v-q1v
        low,high=q1v-1.5*iqr,q3v+1.5*iqr
        st.write(f"IQR lower fence: **{low:,.3f}** · upper fence: **{high:,.3f}** · flagged observations: **{int(((vals<low)|(vals>high)).sum()):,}**")
        st.caption("Outliers are flagged, not automatically removed: pandemic peaks and reporting corrections may be meaningful.")
        st.plotly_chart(px.box(filtered, y=out_col, points=False, title=f"Distribution of {out_col}"),use_container_width=True)

elif page == "Machine Learning":
    st.subheader("Machine Learning laboratory")
    st.caption("Chronological train/test split is used for time-series data to reduce leakage. Forecasts are demonstrations of reported trends, not clinical or official public-health forecasts.")
    country = st.selectbox("Forecast country", countries, index=countries.index("India") if "India" in countries else 0)
    target_choice = st.selectbox("Target",[c for c in ["new_cases_smoothed_per_million","new_cases_per_million","new_cases_smoothed","new_cases"] if c in df])
    part = df[df.location.eq(country)].sort_values("date").copy()
    part["target"] = pd.to_numeric(part[target_choice],errors="coerce").clip(lower=0)
    part["lag_1"] = part.target.shift(1); part["lag_7"] = part.target.shift(7); part["lag_14"] = part.target.shift(14)
    part["rolling_7"] = part.target.shift(1).rolling(7).mean(); part["rolling_14"] = part.target.shift(1).rolling(14).mean()
    part["month"] = part.date.dt.month; part["day_of_year"] = part.date.dt.dayofyear
    feats=["lag_1","lag_7","lag_14","rolling_7","rolling_14","month","day_of_year"]
    model_df=part.dropna(subset=feats+["target"])
    if len(model_df)<100:
        st.warning("Not enough valid observations for this country/target. Select another country or target.")
    else:
        X=model_df[feats]; y=model_df.target
        split=int(len(model_df)*.8); Xtr,Xte=X.iloc[:split],X.iloc[split:]; ytr,yte=y.iloc[:split],y.iloc[split:]
        model_name=st.selectbox("Regression model",["Random Forest","Linear Regression","Decision Tree"])
        if model_name=="Random Forest": model=RandomForestRegressor(n_estimators=160,max_depth=10,min_samples_leaf=2,random_state=42,n_jobs=-1)
        elif model_name=="Decision Tree": model=DecisionTreeRegressor(max_depth=6,min_samples_leaf=5,random_state=42)
        else: model=LinearRegression()
        if st.button("Train and evaluate model",type="primary"):
            model.fit(Xtr,ytr); pred=np.maximum(model.predict(Xte),0)
            mae=mean_absolute_error(yte,pred); rmse=np.sqrt(mean_squared_error(yte,pred)); r2=r2_score(yte,pred)
            m1,m2,m3=st.columns(3); m1.metric("MAE",f"{mae:,.3f}");m2.metric("RMSE",f"{rmse:,.3f}");m3.metric("R²",f"{r2:.3f}")
            plot=pd.DataFrame({"date":model_df.date.iloc[split:].values,"Actual":yte.values,"Predicted":pred})
            st.plotly_chart(px.line(plot,x="date",y=["Actual","Predicted"],title=f"Actual vs predicted – {country}"),use_container_width=True)
            imp=permutation_importance(model,Xte,yte,n_repeats=5,random_state=42,scoring="neg_mean_absolute_error")
            importance=pd.DataFrame({"feature":feats,"importance":imp.importances_mean}).sort_values("importance",ascending=False)
            st.plotly_chart(px.bar(importance,x="importance",y="feature",orientation="h",title="Permutation feature importance (introductory XAI)"),use_container_width=True)
            pred.tofile if False else None
            st.download_button("Download prediction results",plot.to_csv(index=False).encode(),"covid_forecast_predictions.csv","text/csv")
            st.success("Model trained. Results are evaluated on the later 20% of observations.")
        with st.expander("Optional: chronological cross-validation"):
            if st.button("Run time-series cross-validation"):
                tscv=TimeSeriesSplit(n_splits=4)
                scores=cross_val_score(model,X,y,cv=tscv,scoring="neg_mean_absolute_error")
                st.write(f"Mean CV MAE: **{-scores.mean():,.3f}** · Standard deviation: **{scores.std():,.3f}**")

    st.divider()
    st.markdown("### Trend classification – SVM and KNN")
    st.caption("Classifies the next week's reported case trend as Increasing, Stable or Decreasing. This is a separate educational classification task.")
    part2 = df[df.location.eq(country)].sort_values("date").copy()
    part2["case_value"] = pd.to_numeric(part2[target_choice], errors="coerce").clip(lower=0)
    part2["lag_1"] = part2.case_value.shift(1); part2["lag_7"] = part2.case_value.shift(7); part2["lag_14"] = part2.case_value.shift(14)
    part2["mean_7"] = part2.case_value.shift(1).rolling(7).mean(); part2["mean_14"] = part2.case_value.shift(1).rolling(14).mean()
    part2["future_7"] = part2.case_value.shift(-1).rolling(7).mean().shift(-6)
    part2["trend"] = np.where(part2.future_7 > part2.mean_7 * 1.10, "Increasing", np.where(part2.future_7 < part2.mean_7 * .90, "Decreasing", "Stable"))
    clf_features=["lag_1","lag_7","lag_14","mean_7","mean_14"]
    clf_data=part2.dropna(subset=clf_features+["trend"]).copy()
    if len(clf_data)>100 and clf_data.trend.nunique()>1:
        Xc=clf_data[clf_features]; yc=clf_data.trend
        csplit=int(len(clf_data)*.8); Xctr,Xcte=Xc.iloc[:csplit],Xc.iloc[csplit:]; yctr,ycte=yc.iloc[:csplit],yc.iloc[csplit:]
        clf_name=st.selectbox("Classifier",["Support Vector Machine (SVM)","K-Nearest Neighbors (KNN)","Random Forest Classifier"])
        from sklearn.preprocessing import StandardScaler
        scaler=StandardScaler(); Xctr_s=scaler.fit_transform(Xctr); Xcte_s=scaler.transform(Xcte)
        if clf_name.startswith("Support"):
            clf=SVC(kernel="rbf", class_weight="balanced")
            clf.fit(Xctr_s,yctr); cpred=clf.predict(Xcte_s)
        elif clf_name.startswith("K-Nearest"):
            clf=KNeighborsClassifier(n_neighbors=5)
            clf.fit(Xctr_s,yctr); cpred=clf.predict(Xcte_s)
        else:
            clf=RandomForestClassifier(n_estimators=150,random_state=42,class_weight="balanced")
            clf.fit(Xctr,yctr); cpred=clf.predict(Xcte)
        if st.button("Evaluate trend classifier"):
            st.metric("Classification accuracy",f"{accuracy_score(ycte,cpred):.1%}")
            labels=sorted(yc.unique()); cm=confusion_matrix(ycte,cpred,labels=labels)
            st.dataframe(pd.DataFrame(cm,index=labels,columns=labels),use_container_width=True)
            st.text(classification_report(ycte,cpred,zero_division=0))
    else:
        st.info("Not enough valid observations to create the trend classification task for this country.")

elif page == "Country Clustering":
    st.subheader("Unsupervised learning – K-Means country groups")
    snap=latest_country_rows(filtered)
    features=[c for c in ["total_cases_per_million","total_deaths_per_million","people_fully_vaccinated_per_hundred","population_density","median_age"] if c in snap]
    if len(features)<2:
        st.warning("The dataset does not contain enough clustering indicators.")
    else:
        chosen=st.multiselect("Clustering features",features,default=features[:min(4,len(features))])
        k=st.slider("Number of clusters (K)",2,7,3)
        if len(chosen)>=2 and st.button("Run K-Means",type="primary"):
            work=snap[["location"]+chosen].copy()
            for col in chosen: work[col]=pd.to_numeric(work[col],errors="coerce").replace([np.inf,-np.inf],np.nan).fillna(work[col].median())
            scaler=StandardScaler(); arr=scaler.fit_transform(work[chosen])
            km=KMeans(n_clusters=k,random_state=42,n_init=10); work["cluster"]=km.fit_predict(arr).astype(str)
            xfeat,yfeat=chosen[0],chosen[1]
            st.plotly_chart(px.scatter(work,x=xfeat,y=yfeat,color="cluster",hover_name="location",title="Country clusters"),use_container_width=True)
            st.dataframe(work.sort_values("cluster"),use_container_width=True,hide_index=True)
            st.download_button("Download cluster assignments",work.to_csv(index=False).encode(),"covid_country_clusters.csv","text/csv")
            st.caption("Cluster numbers are arbitrary labels, not rankings. Interpret clusters using their feature profiles.")

elif page == "Tableau & Exports":
    st.subheader("Export cleaned data for Tableau and SQLite")
    latest=latest_country_rows(filtered)
    monthly=filtered.assign(month_start=filtered.date.dt.to_period("M").dt.to_timestamp()).groupby("month_start",as_index=False)[[c for c in ["new_cases","new_deaths"] if c in filtered]].sum(min_count=1)
    cols=[c for c in ["iso_code","continent","location","date","total_cases","new_cases","new_cases_smoothed","total_deaths","new_deaths","people_fully_vaccinated_per_hundred","total_vaccinations_per_hundred","population","total_cases_per_million","total_deaths_per_million","icu_patients_per_million","hosp_patients_per_million"] if c in filtered]
    export_df=filtered[cols]
    st.write("Connect Tableau to these exported CSV files. The country-date table supports date and country filters; monthly and snapshot files support summary sheets.")
    c1,c2,c3=st.columns(3)
    c1.download_button("Country-date data CSV",export_df.to_csv(index=False).encode(),"covid_country_date_tableau.csv","text/csv",use_container_width=True)
    c2.download_button("Latest country snapshot",latest.to_csv(index=False).encode(),"covid_country_snapshot.csv","text/csv",use_container_width=True)
    c3.download_button("Monthly trends CSV",monthly.to_csv(index=False).encode(),"covid_monthly_trends.csv","text/csv",use_container_width=True)
    if st.button("Save current data to SQLite"):
        db=ROOT/"data"/"processed"/"covid_analytics.db"; db.parent.mkdir(parents=True,exist_ok=True)
        with sqlite3.connect(db) as con: export_df.to_sql("covid_records",con,if_exists="replace",index=False)
        st.success(f"Saved SQLite database: {db}")
    st.markdown("**Tableau dashboard suggestions**")
    st.markdown("1. Global overview: KPI cards, monthly case/death trend and country map.\n2. Country comparison: country selector, line chart and per-million bar charts.\n3. Vaccination and healthcare: vaccination timeline, ICU/hospitalization trends and scatter plot.\n4. Predictive analytics: import the downloaded prediction CSV and compare actual vs predicted values.")

else:
    st.subheader("Project methodology and syllabus coverage")
    st.markdown("**Problem statement:** Use public historical COVID-19 data to understand pandemic trends, compare countries, explore vaccination and healthcare indicators, and demonstrate predictive and unsupervised machine learning.")
    mapping=pd.DataFrame([
        ["M1 – Introduction to Data Analytics","Analytics lifecycle; descriptive, diagnostic and predictive analytics; data quality; decision-making; structured data"],
        ["M2 – Python and Data Structures","Variables, conditions, loops, functions, lists, dictionaries, sets, exception handling and file handling (shown in supporting Python modules)"],
        ["M3 – Python for Data Science","CSV import/export, Pandas DataFrames, NumPy, filtering, sorting, grouping, date-time data, SQLite"],
        ["M4 – Data Wrangling","Missing-value report, duplicate removal, type conversion, normalization, outlier detection, data validation"],
        ["M5 – EDA and Machine Learning","Descriptive statistics, correlation, trends, regression, decision trees, random forest, model evaluation, time split, cross-validation, permutation importance, K-Means"],
        ["M6 – Visualization and Tableau","Plotly, Matplotlib/Seaborn in companion scripts, dashboard filters, Tableau CSV exports, trend analysis and predictive visualization"]
    ],columns=["Syllabus module","How the project covers it"])
    st.dataframe(mapping,use_container_width=True,hide_index=True)
    st.markdown("**Limitations and ethical use**")
    st.markdown("- Reported cases/deaths are not the same as all infections/deaths.\n- Missing values do not mean zero.\n- Reporting schedules and testing changed over time.\n- Correlation does not prove causation.\n- Forecasts are educational and should not be used for health decisions.\n- Check the license and metadata of the source indicators before redistribution.")
    st.markdown("**Dataset:** [Our World in Data COVID-19 repository](https://github.com/owid/covid-19-data) · [Current data documentation](https://docs.owid.io/projects/etl/api/covid/)")

st.divider()
st.caption("Academic project prototype • Data source: Our World in Data • Interpret reported indicators with care")
