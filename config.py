"""Application and ML pipeline configuration for TruthLens AI."""

from pathlib import Path
import os


BASE_DIR = Path(__file__).resolve().parent

# Dataset configuration
DATASET_DIR = BASE_DIR / "dataset"
TRUE_CSV_PATH = DATASET_DIR / "True.csv"
FAKE_CSV_PATH = DATASET_DIR / "Fake.csv"
COMBINED_CSV_PATH = DATASET_DIR / "fake_or_real_news.csv"

# Model artifact paths
MODEL_DIR = BASE_DIR / "ml" / "model"
MODEL_PATH = MODEL_DIR / "model.joblib"
VECTORIZER_PATH = MODEL_DIR / "vectorizer.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

# Text validation & API limits
MIN_TEXT_LENGTH = 30
MIN_WORD_COUNT = 5
MAX_TEXT_LENGTH = 25000
MAX_REQUEST_BYTES = 128 * 1024  # 128 KB max JSON payload

# Prediction confidence thresholds
# Probabilities near 0.50 (between 0.40 and 0.60, i.e., top class < 60%) are flagged as low confidence
LOW_CONFIDENCE_THRESHOLD = 0.62

# ML training hyperparameters
RANDOM_STATE = 42
TEST_SIZE = 0.20
TFIDF_MAX_FEATURES = 25000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 3
TFIDF_MAX_DF = 0.90
LOGREG_MAX_ITER = 1000
LOGREG_C = 2.0

# Flask settings
HOST = os.environ.get("TRUTHLENS_HOST", "127.0.0.1")
PORT = int(os.environ.get("TRUTHLENS_PORT", 5000))
DEBUG = os.environ.get("TRUTHLENS_DEBUG", "false").lower() == "true"

APP_NAME = "TruthLens AI"
APP_VERSION = "1.0.0"
