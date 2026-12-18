"""
COVID-19 Global Analytics and Prediction System
Run: python run_project.py
The script downloads the OWID historical CSV, cleans it, performs EDA,
trains forecasting/classification/clustering models, and exports Tableau files.
"""

from pathlib import Path
import sys
import warnings

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from covid_pipeline import run_all

if __name__ == "__main__":
    run_all(ROOT)
