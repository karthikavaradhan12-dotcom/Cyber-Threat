
# ==========================================
# STAGE 10: DATA PREPROCESSING MODULE
# ==========================================

import json
import joblib
import numpy as np
import pandas as pd

from scipy.sparse import issparse
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.config import (
    DATASET_PATH,
    OUTPUT_DATA_DIR,
    TARGET_COLUMN
)


# ==========================================
# 1. LOAD DATASET AND SELECT FEATURES
# ==========================================

def load_data():

    df = pd.read_csv(DATASET_PATH)

    print("Dataset Loaded:", df.shape)

    return df


def prepare_features(df):

    features_path = OUTPUT_DATA_DIR / "essential_features.json"

    with open(features_path, "r") as file:
        essential_features = json.load(file)

    missing_features = [
        col for col in essential_features
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    df["incident_date"] = pd.to_datetime(
        df["incident_date"],
        errors="raise"
    )

    X = df[essential_features].copy()
    y = df[TARGET_COLUMN].copy()

    print("Features:", X.shape)
    print("Target:", y.shape)

    return X, y, df["incident_date"]


# ==========================================
# 2. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==========================================

def chronological_split(X, y, incident_dates):

    sorted_indices = incident_dates.sort_values().index

    X_sorted = X.loc[sorted_indices]
    y_sorted = y.loc[sorted_indices]
    dates_sorted = incident_dates.loc[sorted_indices]

    split_index = int(len(X_sorted) * 0.80)

    split_date = dates_sorted.iloc[split_index]

    train_mask = dates_sorted < split_date
    test_mask = ~train_mask

    X_train = X_sorted.loc[train_mask]
    X_test = X_sorted.loc[test_mask]

    y_train = y_sorted.loc[train_mask]
    y_test = y_sorted.loc[test_mask]

    print("Training Shape:", X_train.shape)
    print("Testing Shape:", X_test.shape)
    print("Split Date:", split_date)

    return X_train, X_test, y_train, y_test


# ==========================================
# 3. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# ==========================================

def identify_feature_types(X_train):

    numerical_features = (
        X_train.select_dtypes(include=["number"])
        .columns.tolist()
    )

    categorical_features = [
        col for col in X_train.columns
        if col not in numerical_features
    ]

    print("Numerical Features:", len(numerical_features))
    print("Categorical Features:", len(categorical_features))

    return numerical_features, categorical_features


# ==========================================
# 4. BUILD PREPROCESSING PIPELINE
# ==========================================

def build_preprocessor(
    numerical_features,
    categorical_features
):

    numerical_transformer = StandardScaler()

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore"
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    print("Preprocessing pipeline created successfully!")

    return preprocessor


# ==========================================
# 5. FIT AND TRANSFORM DATA
# ==========================================

def process_data(
    preprocessor,
    X_train,
    X_test
):

    X_train_processed = preprocessor.fit_transform(X_train)

    X_test_processed = preprocessor.transform(X_test)

    print("Training Processed:", X_train_processed.shape)
    print("Testing Processed:", X_test_processed.shape)

    return X_train_processed, X_test_processed


# ==========================================
# 6. VALIDATE PREPROCESSED DATA
# ==========================================

def validate_data(X_train_processed, X_test_processed):

    def check_finite(data):

        values = data.data if issparse(data) else data

        return np.isfinite(values).all()

    if not check_finite(X_train_processed):
        raise ValueError("Invalid values in training data!")

    if not check_finite(X_test_processed):
        raise ValueError("Invalid values in testing data!")

    print("Preprocessed data validation PASSED!")


# ==========================================
# 7. SAVE PREPROCESSING ARTIFACTS
# ==========================================

def save_preprocessing_artifacts(
    preprocessor,
    X_train_processed,
    X_test_processed,
    y_train,
    y_test
):

    OUTPUT_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        X_train_processed,
        OUTPUT_DATA_DIR / "X_train_processed.joblib"
    )

    joblib.dump(
        X_test_processed,
        OUTPUT_DATA_DIR / "X_test_processed.joblib"
    )

    joblib.dump(
        y_train,
        OUTPUT_DATA_DIR / "y_train.joblib"
    )

    joblib.dump(
        y_test,
        OUTPUT_DATA_DIR / "y_test.joblib"
    )

    joblib.dump(
        preprocessor,
        OUTPUT_DATA_DIR / "preprocessor.joblib"
    )

    print("Preprocessing artifacts saved successfully!")


# ==========================================
# 8. COMPLETE PREPROCESSING WORKFLOW
# ==========================================

def run_preprocessing():

    df = load_data()

    X, y, incident_dates = prepare_features(df)

    X_train, X_test, y_train, y_test = chronological_split(
        X, y, incident_dates
    )

    numerical_features, categorical_features = (
        identify_feature_types(X_train)
    )

    preprocessor = build_preprocessor(
        numerical_features,
        categorical_features
    )

    X_train_processed, X_test_processed = process_data(
        preprocessor,
        X_train,
        X_test
    )

    validate_data(
        X_train_processed,
        X_test_processed
    )

    save_preprocessing_artifacts(
        preprocessor,
        X_train_processed,
        X_test_processed,
        y_train,
        y_test
    )

    print("DATA PREPROCESSING COMPLETED!")


if __name__ == "__main__":
    run_preprocessing()
