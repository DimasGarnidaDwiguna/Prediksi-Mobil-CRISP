"""
Training Script
===============
Run this script once to train and persist the car price prediction model.

Usage
-----
    python src/train.py

Output
------
- models/car_price_model.pkl
- static/images/*.png  (all EDA + evaluation charts)
"""

import os
import sys

# Allow importing sibling modules
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.data_preprocessing import load_and_clean_data, handle_missing_values, get_top10_by_sales
from src.model import train_model, save_model, FEATURE_COLS, TARGET_COL
from src.visualization import (
    plot_top10_sales, plot_top10_price, plot_top10_attributes,
    plot_correlation_heatmap, plot_price_distribution,
    plot_scatter_actual_vs_predicted,
)


DATA_PATH = os.path.join(BASE_DIR, "data", "Car_sales.xlsx")
MODEL_DIR = os.path.join(BASE_DIR, "models")


def run_pipeline():
    print("=" * 60)
    print("  Car Price Prediction — CRISP-DM Training Pipeline")
    print("=" * 60)

    # ── 1. Business Understanding ─────────────────────────────────
    print("\n[1/6] Business Understanding")
    print("  Goal: Predict car prices to support production planning.")
    print("  Target: Price_in_thousands")
    print(f"  Features: {FEATURE_COLS}")

    # ── 2. Data Understanding ─────────────────────────────────────
    print("\n[2/6] Data Understanding — Loading dataset …")
    df_raw = load_and_clean_data(DATA_PATH)
    print(f"  Rows: {len(df_raw)}  |  Columns: {len(df_raw.columns)}")
    print("  Missing values before imputation:")
    print(df_raw.isnull().sum()[df_raw.isnull().sum() > 0].to_string())

    # ── 3. Data Preparation ───────────────────────────────────────
    print("\n[3/6] Data Preparation — Handling missing values …")
    df_clean = handle_missing_values(df_raw)
    print(f"  Clean dataset: {len(df_clean)} rows")

    # ── 4. EDA Charts ─────────────────────────────────────────────
    print("\n[4/6] Exploratory Data Analysis — Generating charts …")
    top10 = get_top10_by_sales(df_clean)
    print("  Top 10 by sales:")
    print(top10[["Car_Name", "Sales", "Price"]].to_string(index=False))

    plot_top10_sales(top10)
    plot_top10_price(top10)
    plot_top10_attributes(top10)
    plot_correlation_heatmap(df_clean)
    plot_price_distribution(df_clean)
    print("  Charts saved to static/images/")

    # ── 5. Modeling ───────────────────────────────────────────────
    print("\n[5/6] Modeling — Training Linear Regression …")
    model, le, scaler, metrics, X_test, y_test, y_pred, feature_names = train_model(df_clean)

    print(f"  Training samples : {metrics['n_train']}")
    print(f"  Test samples     : {metrics['n_test']}")
    print(f"  RMSE             : {metrics['rmse']} (USD thousands)")
    print(f"  R² (test)        : {metrics['r2_test']}")
    print(f"  R² (train)       : {metrics['r2_train']}")

    plot_scatter_actual_vs_predicted(y_test, y_pred, metrics)
    print("  Evaluation chart saved.")

    save_model(model, le, scaler, feature_names, MODEL_DIR)

    # ── 6. Sample Prediction ──────────────────────────────────────
    print("\n[6/6] Sample Prediction — Recommending top-spec car …")
    from src.model import predict_price, load_model
    artifacts = load_model(MODEL_DIR)

    sample = {
        "Engine_size": 3.0,
        "Horsepower": 200.0,
        "Wheelbase": 108.0,
        "Width": 70.0,
        "Length": 190.0,
        "Curb_weight": 3300.0,
        "Fuel_capacity": 17.0,
        "Fuel_efficiency": 25.0,
        "Vehicle_type": "Passenger",
    }
    predicted = predict_price(artifacts, sample)
    print(f"  Input spec  : {sample}")
    print(f"  Predicted price : ${predicted}K  (USD {predicted * 1000:,.0f})")

    print("\n" + "=" * 60)
    print("  Pipeline complete. Run `python app.py` to start the web app.")
    print("=" * 60)


if __name__ == "__main__":
    run_pipeline()
