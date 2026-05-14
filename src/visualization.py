"""
Visualization Module
====================
Generates and saves all EDA and evaluation charts.
"""

import os
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

# Consistent style
PALETTE = sns.color_palette("viridis", 10)
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "static", "images")


def _ensure_dir():
    os.makedirs(FIG_DIR, exist_ok=True)


def _save(fig, name: str) -> str:
    _ensure_dir()
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=120)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ #
#  EDA Charts                                                          #
# ------------------------------------------------------------------ #

def plot_top10_sales(top10: pd.DataFrame) -> str:
    """Bar chart: top 10 cars by total sales."""
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(top10["Car_Name"][::-1], top10["Sales"][::-1], color=PALETTE)
    ax.set_xlabel("Sales (thousands of units)", fontsize=12)
    ax.set_title("Top 10 Cars by Total Sales Volume", fontsize=14, fontweight="bold")
    ax.bar_label(bars, fmt="%.0f", padding=4, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, "top10_sales.png")


def plot_top10_price(top10: pd.DataFrame) -> str:
    """Bar chart: average price of top 10 cars."""
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = sns.color_palette("magma", len(top10))
    bars = ax.barh(top10["Car_Name"][::-1], top10["Price"][::-1], color=colors[::-1])
    ax.set_xlabel("Average Price (USD thousands)", fontsize=12)
    ax.set_title("Average Price of Top 10 Best-Selling Cars", fontsize=14, fontweight="bold")
    ax.bar_label(bars, fmt="$%.1fK", padding=4, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, "top10_price.png")


def plot_top10_attributes(top10: pd.DataFrame) -> str:
    """Multi-panel chart: Horsepower, Fuel Efficiency, Engine Size for top 10."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    attrs = [
        ("Horsepower", "Horsepower (HP)", "plasma"),
        ("Fuel_efficiency", "Fuel Efficiency (MPG)", "cividis"),
        ("Engine_size", "Engine Size (L)", "coolwarm"),
    ]
    for ax, (col, label, cmap) in zip(axes, attrs):
        vals = top10[col][::-1]
        names = top10["Car_Name"][::-1]
        colors = sns.color_palette(cmap, len(vals))
        bars = ax.barh(names, vals, color=colors)
        ax.set_xlabel(label, fontsize=10)
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Key Attributes of Top 10 Best-Selling Cars", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save(fig, "top10_attributes.png")


def plot_correlation_heatmap(df: pd.DataFrame) -> str:
    """Correlation heatmap of numeric features."""
    cols = [
        "Price_in_thousands", "Engine_size", "Horsepower",
        "Wheelbase", "Width", "Length", "Curb_weight",
        "Fuel_capacity", "Fuel_efficiency",
    ]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn", ax=ax,
                linewidths=0.5, square=True, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "correlation_heatmap.png")


def plot_price_distribution(df: pd.DataFrame) -> str:
    """Histogram + KDE for Price_in_thousands."""
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(df["Price_in_thousands"].dropna(), kde=True, bins=25,
                 color="#4c72b0", edgecolor="white", ax=ax)
    ax.set_xlabel("Price (USD thousands)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("Distribution of Car Prices", fontsize=14, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, "price_distribution.png")


# ------------------------------------------------------------------ #
#  Model Evaluation Chart                                              #
# ------------------------------------------------------------------ #

def plot_scatter_actual_vs_predicted(y_test, y_pred, metrics: dict) -> str:
    """Scatter plot: actual vs. predicted prices with regression line."""
    fig, ax = plt.subplots(figsize=(8, 7))

    ax.scatter(y_test, y_pred, alpha=0.65, edgecolors="none",
               c="#2196F3", s=60, label="Predictions")

    lim_min = min(y_test.min(), y_pred.min()) * 0.9
    lim_max = max(y_test.max(), y_pred.max()) * 1.1
    ax.plot([lim_min, lim_max], [lim_min, lim_max], "r--", lw=2, label="Perfect fit")

    # Annotation box
    textstr = (
        f"RMSE : {metrics['rmse']:.2f}K\n"
        f"R²   : {metrics['r2_test']:.4f}\n"
        f"Train R²: {metrics['r2_train']:.4f}"
    )
    props = dict(boxstyle="round", facecolor="lightyellow", alpha=0.8)
    ax.text(0.04, 0.96, textstr, transform=ax.transAxes, fontsize=10,
            verticalalignment="top", bbox=props)

    ax.set_xlabel("Actual Price (USD thousands)", fontsize=12)
    ax.set_ylabel("Predicted Price (USD thousands)", fontsize=12)
    ax.set_title("Actual vs. Predicted Car Prices — Linear Regression", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, "actual_vs_predicted.png")
