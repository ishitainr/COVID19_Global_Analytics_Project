# Tableau Dashboard Build Guide

Open Tableau and connect to **Text file**. Select the CSV files from `outputs/tableau/`.

## Recommended dashboard sheets

1. **KPI – Reported cases:** Use `country_latest_snapshot.csv`; SUM(total_cases). Add a clear date/source note.
2. **KPI – Reported deaths:** SUM(total_deaths).
3. **Top 10 countries:** location vs total_cases; sort descending and apply Top 10 filter.
4. **Cases over time:** `country_date_tableau.csv`; date on Columns, new_cases_smoothed on Rows, location on Color. Filter to a manageable set of countries.
5. **Vaccination trends:** date vs people_fully_vaccinated_per_hundred; filter by country.
6. **Country map:** location as geographic role and total_cases_per_million as color. Verify Tableau's country-name matching.
7. **Forecast comparison:** `forecast_predictions.csv`; date vs actual and selected model prediction. Reshape/pivot the model columns in Tableau if necessary.
8. **Country clusters:** `country_clusters.csv`; use two indicators on Columns/Rows and cluster on Color.

## Interactivity
Add filters for date, country and continent. Use dashboard actions to filter other charts when a country is selected. Include a text note explaining that COVID reporting practices changed over time and that correlations do not prove causation.

## Important
The KPI snapshot is each country's last available observation, not necessarily the same calendar date for every country. For a fair comparison, create a common-date filter or use a consistent reporting window.

## Optional TabPy integration

The dashboard exports model predictions as CSV so they can be visualized directly in Tableau. If your instructor specifically asks for Tableau to call a Python model through TabPy:

1. Install TabPy in the same Python environment: `pip install tabpy`.
2. Start the server: `tabpy` (default local endpoint is `http://localhost:9004`).
3. In Tableau, open **Help → Settings and Performance → Manage Analytics Extensions Connections** (menu wording may vary by Tableau version).
4. Select TabPy, enter `localhost` and port `9004`, then test the connection.
5. Publish a small, tested Python function as a TabPy endpoint and call it from a Tableau calculated field using `SCRIPT_REAL` or the appropriate SCRIPT function.
6. Never send personal or sensitive health information to an external endpoint. This project uses aggregated public country-level records.

For the college demo, CSV prediction exports are the simpler and more reliable approach; TabPy is an optional extension.
