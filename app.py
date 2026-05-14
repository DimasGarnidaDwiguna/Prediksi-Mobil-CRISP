"""
Car Price Prediction — Flask Web Application
============================================
Serves the prediction UI and exposes a JSON prediction API.

Run
---
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import sys
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from flask import Flask, render_template, request, jsonify, send_from_directory

from src.data_preprocessing import load_and_clean_data, handle_missing_values, get_top10_by_sales
from src.model import load_model, predict_price, get_vehicle_types
from src.visualization import (
    plot_top10_sales, plot_top10_price, plot_top10_attributes,
    plot_correlation_heatmap, plot_price_distribution,
    plot_scatter_actual_vs_predicted,
)

# ── Flask setup ──────────────────────────────────────────────────────
app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)
app.config["SECRET_KEY"] = "car-prediction-2026"

DATA_PATH = os.path.join(BASE_DIR, "data", "Car_sales.xlsx")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# ── Global state (loaded once at startup) ────────────────────────────
_artifacts = None
_df_clean  = None
_top10     = None
_metrics   = None


def _ensure_ready():
    """Load model + data. Train if model file doesn't exist yet."""
    global _artifacts, _df_clean, _top10, _metrics

    if _artifacts is not None:
        return

    # Data
    df_raw   = load_and_clean_data(DATA_PATH)
    _df_clean = handle_missing_values(df_raw)
    _top10   = get_top10_by_sales(_df_clean)

    # Charts (generate once; skip if already present)
    _gen_charts()

    # Model
    model_path = os.path.join(MODEL_DIR, "car_price_model.pkl")
    if not os.path.exists(model_path):
        _train_and_save()

    _artifacts = load_model(MODEL_DIR)


def _gen_charts():
    img_dir = os.path.join(BASE_DIR, "static", "images")
    os.makedirs(img_dir, exist_ok=True)

    # Only regenerate if files don't exist
    charts = {
        "top10_sales.png":        lambda: plot_top10_sales(_top10),
        "top10_price.png":        lambda: plot_top10_price(_top10),
        "top10_attributes.png":   lambda: plot_top10_attributes(_top10),
        "correlation_heatmap.png":lambda: plot_correlation_heatmap(_df_clean),
        "price_distribution.png": lambda: plot_price_distribution(_df_clean),
    }
    for fname, fn in charts.items():
        path = os.path.join(img_dir, fname)
        if not os.path.exists(path):
            fn()


def _train_and_save():
    global _metrics
    from src.model import train_model, save_model
    from src.visualization import plot_scatter_actual_vs_predicted

    model, le, scaler, metrics, X_test, y_test, y_pred, feature_names = train_model(_df_clean)
    _metrics = metrics
    plot_scatter_actual_vs_predicted(y_test, y_pred, metrics)
    save_model(model, le, scaler, feature_names, MODEL_DIR)


# ── Routes ───────────────────────────────────────────────────────────

@app.route("/")
def index():
    _ensure_ready()
    top10_data = _top10[["Car_Name", "Sales", "Price", "Horsepower",
                          "Fuel_efficiency", "Engine_size"]].to_dict(orient="records")
    vehicle_types = get_vehicle_types(_artifacts)
    return render_template(
        "index.html",
        top10=top10_data,
        vehicle_types=vehicle_types,
    )


@app.route("/predict", methods=["POST"])
def predict():
    _ensure_ready()
    try:
        data = request.get_json(force=True)
        price = predict_price(_artifacts, data)
        return jsonify({"success": True, "price": price, "price_full": price * 1000})
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.route("/eda")
def eda():
    _ensure_ready()
    images = [
        ("top10_sales.png",        "Top 10 Cars by Sales Volume"),
        ("top10_price.png",        "Average Price of Top 10 Cars"),
        ("top10_attributes.png",   "Key Attributes of Top 10 Cars"),
        ("price_distribution.png", "Price Distribution"),
        ("correlation_heatmap.png","Feature Correlation Heatmap"),
        ("actual_vs_predicted.png","Actual vs. Predicted (Model Evaluation)"),
    ]
    return render_template("eda.html", images=images)


@app.route("/api/top10")
def api_top10():
    _ensure_ready()
    return jsonify(_top10.to_dict(orient="records"))


@app.route("/api/metrics")
def api_metrics():
    _ensure_ready()
    # Load metrics from model if not in memory
    if _metrics is None:
        # Re-evaluate
        from src.model import train_model
        _, _, _, metrics, _, _, _, _ = train_model(_df_clean)
        return jsonify(metrics)
    return jsonify(_metrics)


if __name__ == "__main__":
    # Auto-train on first run
    print("Starting Car Price Prediction App …")
    _ensure_ready()
    print("Ready! Open http://127.0.0.1:5000")
    app.run(debug=False, host="0.0.0.0", port=5000)
