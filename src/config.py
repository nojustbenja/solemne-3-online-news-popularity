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
DATASET_NAME = "Online News Popularity"
UCI_DATASET_URL = "https://archive.ics.uci.edu/dataset/332/online+news+popularity"
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/332/online+news+popularity.zip"
RAW_CSV_PATH = RAW_DATA_DIR / "OnlineNewsPopularity.csv"
SAMPLE_80_PATH = PROCESSED_DATA_DIR / "sample_80.csv"
TRAIN_PATH = PROCESSED_DATA_DIR / "train.csv"
TEST_PATH = PROCESSED_DATA_DIR / "test.csv"

# Model artifacts
FINAL_PIPELINE_PATH = MODELS_DIR / "final_pipeline.joblib"
METRICS_JSON_PATH = MODELS_DIR / "metrics.json"

# Reproducibility
# Fixed random seed for the whole project.
# NOTE: If an official group number is assigned by the course, update SEED here
# so all notebooks, sampling (80% stratified), and CV splits stay 100% consistent.
SEED = 7319

# Sampling & target configuration
SAMPLE_FRACTION = 0.80
TEST_SIZE = 0.30
CV_FOLDS = 5

# Binary classification target threshold (Fernandes et al., 2015 standard cutoff)
TARGET_RAW_COL = "shares"
TARGET_COL = "is_popular"
POPULARITY_THRESHOLD = 1400

# Non-predictive metadata columns from UCI documentation
NON_PREDICTIVE_COLS = ["url", "timedelta"]
