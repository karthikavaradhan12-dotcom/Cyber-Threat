
# ==========================================
# CONFIGURATION FILE
# ==========================================

from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset path
DATASET_PATH = (
    PROJECT_ROOT / "dataset" / "Cyber_06 (1).csv"
)

# Model directory
MODEL_DIR = PROJECT_ROOT / "models"

# Saved model paths
BEST_MODEL_PATH = MODEL_DIR / "best_model.joblib"

PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"

# Output directories
OUTPUT_DIR = PROJECT_ROOT / "outputs"

OUTPUT_DATA_DIR = OUTPUT_DIR / "data"

OUTPUT_MODELS_DIR = OUTPUT_DIR / "models"

OUTPUT_REPORTS_DIR = OUTPUT_DIR / "reports"

# Target column
TARGET_COLUMN = "time_to_detection_hours"

print("Project configuration loaded successfully!")