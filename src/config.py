"""Central configuration for the Solemne III — Online News Popularity project."""

from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"

# Dataset metadata (UCI Machine Learning Repository)
UCI_DATASET_URL = "https://archive.ics.uci.edu/dataset/332/online+news+popularity"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/332/online+news+popularity.zip"
RAW_CSV_PATH = RAW_DATA_DIR / "OnlineNewsPopularity.csv"
SAMPLE_80_PATH = PROCESSED_DATA_DIR / "official" / "sample_80.csv"
# Derivado de sample_80.csv (solo shares e is_weekend) y versionado: es lo que lee
# la pestaña 1 del dashboard, porque sample_80.csv no se distribuye con el repo.
DASHBOARD_SHARES_PATH = PROCESSED_DATA_DIR / "official" / "dashboard_shares.csv"

# Model artifacts
FINAL_PIPELINE_PATH = MODELS_DIR / "final_pipeline.joblib"
METRICS_JSON_PATH = MODELS_DIR / "metrics.json"

# Reproducibility
# El usuario confirmó el número; la ratificación del criterio es independiente.
GROUP_NUMBER = 20
GROUP_NUMBER_CONFIRMED = True
OFFICIAL_SEED = GROUP_NUMBER
DEV_SEED = 7319  # Solo para reproducir los resultados DEV históricos.
# Activado tras revisar la integración del Rol 2 y con la aprobación del grupo (issue #4, 2026-12-03).
ROLE2_INTEGRATION_APPROVED = True

# Binary classification target threshold (Fernandes et al., 2015 standard cutoff)
TARGET_RAW_COL = "shares"
TARGET_COL = "is_popular"
POPULARITY_THRESHOLD = 1400

# Non-predictive metadata columns from UCI documentation
NON_PREDICTIVE_COLS = ["url", "timedelta"]
