"""Central configuration constants and file paths for the project."""

from pathlib import Path

# Project directory layout
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Input dataset and saved artifacts
DATA_PATH = DATA_DIR / "amazon_reviews.csv"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
LOGREG_MODEL_PATH = MODELS_DIR / "logistic_regression_model.joblib"
NB_MODEL_PATH = MODELS_DIR / "naive_bayes_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

# Reproducibility and ML hyperparameters
RANDOM_STATE = 42
TEST_SIZE = 0.20  # 80% training, 20% testing
TFIDF_MAX_FEATURES = 5000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2

# Label mapping used across training and inference
SENTIMENT_TO_LABEL = {"Negative": 0, "Positive": 1}
LABEL_TO_SENTIMENT = {0: "Negative", 1: "Positive"}
