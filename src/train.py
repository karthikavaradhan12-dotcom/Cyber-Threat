
# ==========================================
# TRAINING MODULE
# ==========================================

import time
import joblib

from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    AdaBoostRegressor
)

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

from src.config import (
    OUTPUT_DATA_DIR,
    OUTPUT_MODELS_DIR
)


# ==========================================
# 1. LOAD PREPROCESSED DATA
# ==========================================

def load_preprocessed_data():

    X_train = joblib.load(
        OUTPUT_DATA_DIR / "X_train_processed.joblib"
    )

    X_test = joblib.load(
        OUTPUT_DATA_DIR / "X_test_processed.joblib"
    )

    y_train = joblib.load(
        OUTPUT_DATA_DIR / "y_train.joblib"
    )

    y_test = joblib.load(
        OUTPUT_DATA_DIR / "y_test.joblib"
    )

    return X_train, X_test, y_train, y_test


# ==========================================
# 2. INITIALIZE MODELS
# ==========================================

def initialize_models():

    models = {
        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            random_state=42
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            random_state=42,
            n_jobs=-1
        ),

        "LightGBM": LGBMRegressor(
            n_estimators=100,
            learning_rate=0.1,
            random_state=42,
            verbosity=-1
        ),

        "CatBoost": CatBoostRegressor(
            iterations=100,
            learning_rate=0.1,
            depth=6,
            random_seed=42,
            verbose=0
        ),

        "AdaBoost": AdaBoostRegressor(
            n_estimators=100,
            learning_rate=0.1,
            random_state=42
        )
    }

    return models


# ==========================================
# 3. TRAIN MODELS
# ==========================================

def train_models(models, X_train, y_train):

    trained_models = {}
    training_times = {}

    for name, model in models.items():

        print(f"Training {name}...")

        start_time = time.time()

        model.fit(X_train, y_train)

        end_time = time.time()

        trained_models[name] = model
        training_times[name] = end_time - start_time

        print(f"{name} training completed.")

    return trained_models, training_times


# ==========================================
# 4. GENERATE PREDICTIONS
# ==========================================

def generate_predictions(trained_models, X_test):

    predictions = {}

    for name, model in trained_models.items():

        predictions[name] = model.predict(X_test)

    return predictions


# ==========================================
# 5. SAVE TRAINING ARTIFACTS
# ==========================================

def save_training_artifacts(
    trained_models,
    predictions,
    training_times
):

    OUTPUT_MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        trained_models,
        OUTPUT_MODELS_DIR / "trained_models.joblib"
    )

    joblib.dump(
        predictions,
        OUTPUT_DATA_DIR / "model_predictions.joblib"
    )

    joblib.dump(
        training_times,
        OUTPUT_DATA_DIR / "training_times.joblib"
    )

    print("Training artifacts saved successfully!")


# ==========================================
# 6. COMPLETE TRAINING PIPELINE
# ==========================================

def run_training():

    X_train, X_test, y_train, y_test = (
        load_preprocessed_data()
    )

    models = initialize_models()

    trained_models, training_times = train_models(
        models,
        X_train,
        y_train
    )

    predictions = generate_predictions(
        trained_models,
        X_test
    )

    save_training_artifacts(
        trained_models,
        predictions,
        training_times
    )

    print("Training pipeline completed successfully!")

    return trained_models, predictions, training_times


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    run_training()
