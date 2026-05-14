"""
Model Training Module
=====================
Trains a Linear Regression model to predict car price (Price_in_thousands).
Follows CRISP-DM modeling phase.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score


# ---------- Feature Selection ----------
FEATURE_COLS = [
    "Engine_size",
    "Horsepower",
    "Wheelbase",
    "Width",
    "Length",
    "Curb_weight",
    "Fuel_capacity",
    "Fuel_efficiency",
    "Vehicle_type",          # categorical → encoded
]
TARGET_COL = "Price_in_thousands"


def encode_features(df: pd.DataFrame):
    """
    Encode categorical features and return:
    - X : feature matrix (numpy array)
    - y : target vector
    - le: fitted LabelEncoder for Vehicle_type
    - scaler: fitted StandardScaler
    - feature_names: list of feature names after encoding
    """
    df = df.copy()

    # Encode Vehicle_type
    le = LabelEncoder()
    df["Vehicle_type_enc"] = le.fit_transform(df["Vehicle_type"].astype(str))

    numeric_features = [c for c in FEATURE_COLS if c != "Vehicle_type"]
    all_features = numeric_features + ["Vehicle_type_enc"]

    X = df[all_features].values
    y = df[TARGET_COL].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, le, scaler, all_features


def train_model(df: pd.DataFrame):
    """
    Train a Linear Regression model.

    Returns
    -------
    model     : trained LinearRegression
    le        : LabelEncoder for Vehicle_type
    scaler    : StandardScaler
    metrics   : dict with rmse, r2_train, r2_test
    X_test    : scaled test features
    y_test    : actual test targets
    y_pred    : predicted test targets
    feature_names : list of feature column names
    """
    X, y, le, scaler, feature_names = encode_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_train_pred = model.predict(X_train)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2_test = r2_score(y_test, y_pred)
    r2_train = r2_score(y_train, y_train_pred)

    metrics = {
        "rmse": round(rmse, 4),
        "r2_test": round(r2_test, 4),
        "r2_train": round(r2_train, 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    return model, le, scaler, metrics, X_test, y_test, y_pred, feature_names


def save_model(model, le, scaler, feature_names, model_dir: str = "models"):
    """Persist model artifacts to disk."""
    os.makedirs(model_dir, exist_ok=True)
    artifacts = {
        "model": model,
        "label_encoder": le,
        "scaler": scaler,
        "feature_names": feature_names,
        "feature_cols": FEATURE_COLS,
    }
    path = os.path.join(model_dir, "car_price_model.pkl")
    with open(path, "wb") as f:
        pickle.dump(artifacts, f)
    print(f"[✓] Model saved to {path}")
    return path


def load_model(model_dir: str = "models"):
    """Load persisted model artifacts."""
    path = os.path.join(model_dir, "car_price_model.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found at {path}. "
            "Run 'python src/train.py' first to train and save the model."
        )
    with open(path, "rb") as f:
        artifacts = pickle.load(f)
    return artifacts


def predict_price(artifacts: dict, input_data: dict) -> float:
    """
    Predict car price given a dict of raw feature values.

    Parameters
    ----------
    artifacts : output of load_model()
    input_data: dict with keys matching FEATURE_COLS

    Returns
    -------
    predicted price in thousands (USD)
    """
    model = artifacts["model"]
    le = artifacts["label_encoder"]
    scaler = artifacts["scaler"]
    feature_names = artifacts["feature_names"]

    row = {}
    for col in FEATURE_COLS:
        if col == "Vehicle_type":
            row["Vehicle_type_enc"] = le.transform([input_data.get(col, "Passenger")])[0]
        else:
            row[col] = float(input_data.get(col, 0))

    x = np.array([[row[f] for f in feature_names]])
    x_scaled = scaler.transform(x)
    price = model.predict(x_scaled)[0]
    return round(max(price, 0), 2)


def get_vehicle_types(artifacts: dict) -> list:
    """Return list of known vehicle types from the encoder."""
    return list(artifacts["label_encoder"].classes_)
