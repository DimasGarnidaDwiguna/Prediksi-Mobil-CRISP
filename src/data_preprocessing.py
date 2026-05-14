"""
Data Preprocessing Module
=========================
Handles loading and cleaning the Car_sales dataset.
Decodes columns that Excel mis-formatted as dates back to numeric values.
"""

import pandas as pd
import numpy as np
import datetime
import os


def decode_date_as_numeric(val):
    """
    Convert an Excel-mis-formatted date back to its original numeric value.
    Pattern discovered: original decimal X.Y was stored as day=X, month=Y in date form.
    Formula: numeric = day + month / 10
    """
    if isinstance(val, (datetime.datetime, pd.Timestamp)):
        return val.day + val.month / 10
    try:
        f = float(val)
        # Large numbers are likely already raw Excel serials stored as floats
        if f > 1000:
            # Convert Excel serial to date and decode
            dt = pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(f))
            return dt.day + dt.month / 10
        return f
    except (TypeError, ValueError):
        return np.nan


def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """
    Load Car_sales.xlsx and return a clean DataFrame.

    Steps
    -----
    1. Read all columns as raw (no dtype inference for problematic cols).
    2. Fix date-encoded numeric columns: Price_in_thousands, Engine_size, Fuel_capacity.
    3. Cast all expected numeric columns to float.
    4. Drop duplicates.
    5. Report missing values.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found: {filepath}")

    raw = pd.read_excel(filepath)

    # Rename column with leading underscores for clarity
    raw.rename(columns={"__year_resale_value": "Year_resale_value"}, inplace=True)

    # ---------- Fix mis-encoded date columns ----------
    date_encoded_cols = ["Price_in_thousands", "Engine_size", "Fuel_capacity"]
    for col in date_encoded_cols:
        raw[col] = raw[col].apply(decode_date_as_numeric)

    # ---------- Ensure proper numeric types ----------
    numeric_cols = [
        "Sales_in_thousands", "Year_resale_value", "Price_in_thousands",
        "Engine_size", "Horsepower", "Wheelbase", "Width", "Length",
        "Curb_weight", "Fuel_capacity", "Fuel_efficiency", "Power_perf_factor",
    ]
    for col in numeric_cols:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    # ---------- Fix Latest_Launch ----------
    raw["Latest_Launch"] = pd.to_datetime(raw["Latest_Launch"], errors="coerce")

    # ---------- Drop exact duplicates ----------
    raw.drop_duplicates(inplace=True)
    raw.reset_index(drop=True, inplace=True)

    return raw


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strategy
    --------
    - Numeric columns  → fill with column median.
    - Categorical cols → fill with mode (most frequent).
    - Rows where Price_in_thousands is still NaN after imputation are dropped
      because price is the target variable.
    """
    df = df.copy()

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    for col in numeric_cols:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

    for col in categorical_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)

    # Drop rows without a valid price target
    df = df.dropna(subset=["Price_in_thousands"])
    # Final safety: drop any remaining NaN rows
    df = df.dropna(subset=[c for c in df.columns if df[c].dtype != object and c != "Latest_Launch"])
    df = df.reset_index(drop=True)

    return df


def get_top10_by_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Return top-10 models ranked by Sales_in_thousands."""
    top10 = (
        df.groupby(["Manufacturer", "Model"])
        .agg(
            Sales=("Sales_in_thousands", "sum"),
            Price=("Price_in_thousands", "mean"),
            Horsepower=("Horsepower", "mean"),
            Fuel_efficiency=("Fuel_efficiency", "mean"),
            Engine_size=("Engine_size", "mean"),
        )
        .reset_index()
        .sort_values("Sales", ascending=False)
        .head(10)
    )
    top10["Car_Name"] = top10["Manufacturer"] + " " + top10["Model"]
    return top10
