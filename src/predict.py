import joblib
import pandas as pd
from pathlib import Path


# ==========================================
# STAGE 16: LOAD FINAL ML PIPELINE
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PIPELINE_PATH = (
    PROJECT_ROOT
    / "machine_learning"
    / "artifacts"
    / "production"
    / "detection_delay_pipeline.joblib"
)


def load_pipeline():

    if not PIPELINE_PATH.exists():
        raise FileNotFoundError(
            f"Pipeline file not found: {PIPELINE_PATH}"
        )

    pipeline = joblib.load(PIPELINE_PATH)

    return pipeline


# ==========================================
# STAGE 16.1: PREDICT DETECTION DELAY
# ==========================================

def predict_detection_delay(input_data):

    pipeline = load_pipeline()

    expected_features = list(
        pipeline.named_steps["preprocessor"].feature_names_in_
    )

    # Check input type
    if not isinstance(input_data, dict):
        raise TypeError("Input must be a dictionary.")

    # Check missing features
    missing_features = [
        feature
        for feature in expected_features
        if feature not in input_data
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Create input DataFrame in correct order
    input_df = pd.DataFrame(
        [input_data],
        columns=expected_features
    )

    # Generate prediction
    prediction = pipeline.predict(input_df)

    predicted_hours = float(prediction[0])

    # Apply minimum detection time constraint
    predicted_hours = max(predicted_hours, 0.1)

    return predicted_hours