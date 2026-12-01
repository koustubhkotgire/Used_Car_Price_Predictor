"""
model.py
--------
Loads the trained Linear Regression pipeline and exposes a
predict_price() function. If the saved .pkl fails to load due to a
scikit-learn version mismatch, it automatically retrains from the CSV.
"""

import os
import pickle
import warnings
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
PKL_PATH  = os.path.join(BASE_DIR, "LinearRegressionModel.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "Cleaned_Car_data.csv")

# ── Load dataset (needed for valid-value lists) ───────────────────────────────
df = pd.read_csv(DATA_PATH)

COMPANIES  = sorted(df["company"].unique().tolist())
FUEL_TYPES = df["fuel_type"].unique().tolist()
YEAR_MIN   = int(df["year"].min())
YEAR_MAX   = int(df["year"].max())
CAR_NAMES  = sorted(df["name"].unique().tolist())


# ── Retrain from scratch ─────────────────────────────────────────────────────
def _retrain() -> object:
    """Retrain the pipeline on the CSV and save a fresh .pkl."""
    print("[model] Retraining from CSV …")

    # Ensure numeric dtypes before training
    df["year"]       = df["year"].astype(int)
    df["kms_driven"] = df["kms_driven"].astype(int)

    X = df[["name", "company", "year", "kms_driven", "fuel_type"]]
    y = df["Price"]

    # Fit OHE on full data so every category is known
    # sparse_output=False required for newer scipy versions
    ohe = OneHotEncoder(sparse_output=False)
    ohe.fit(X[["name", "company", "fuel_type"]])

    column_trans = make_column_transformer(
        (OneHotEncoder(categories=ohe.categories_, sparse_output=False),
         ["name", "company", "fuel_type"]),
        remainder="passthrough"
    )

    # Search 1000 random states for best R² (same as notebook)
    best_score, best_state = -1, 0
    for i in range(1000):
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.1, random_state=i
        )
        p = make_pipeline(column_trans, LinearRegression())
        p.fit(X_tr, y_tr)
        s = r2_score(y_te, p.predict(X_te))
        if s > best_score:
            best_score, best_state = s, i

    # Final fit with best state
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.1, random_state=best_state
    )
    pipe = make_pipeline(column_trans, LinearRegression())
    pipe.fit(X_tr, y_tr)

    print(f"[model] Best random_state={best_state}, R²={best_score:.4f}")

    with open(PKL_PATH, "wb") as f:
        pickle.dump(pipe, f)

    return pipe


# ── Load or retrain ───────────────────────────────────────────────────────────
def _load_pipeline() -> object:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with open(PKL_PATH, "rb") as f:
                pipe = pickle.load(f)
        # Quick smoke-test: predict a known row
        test = pd.DataFrame(
            columns=["name", "company", "year", "kms_driven", "fuel_type"],
            data=np.array(
                ["Maruti Suzuki Swift", "Maruti", 2015, 50000, "Petrol"]
            ).reshape(1, 5),
        )
        pipe.predict(test)
        print("[model] Loaded existing .pkl successfully.")
        return pipe
    except Exception as e:
        print(f"[model] .pkl load failed ({e}). Retraining …")
        return _retrain()


pipe = _load_pipeline()


# ── Public API ────────────────────────────────────────────────────────────────
def predict_price(name: str, company: str, year: int,
                  kms_driven: int, fuel_type: str) -> int:
    """
    Returns estimated resale price (₹) as an integer.

    Parameters
    ----------
    name       : Car model name, e.g. 'Maruti Suzuki Swift'
    company    : Brand, must be in COMPANIES list
    year       : Year of purchase (1995–2019)
    kms_driven : Total kilometres driven
    fuel_type  : 'Petrol', 'Diesel', or 'LPG'
    """
    # Use a dict-based DataFrame so dtypes are set correctly
    input_df = pd.DataFrame({
        "name":       [str(name)],
        "company":    [str(company)],
        "year":       [int(year)],
        "kms_driven": [int(kms_driven)],
        "fuel_type":  [str(fuel_type)],
    })
    price = int(pipe.predict(input_df)[0])
    return max(0, price)   # clamp negatives


def format_price(price: int) -> str:
    """Format price in Indian style: ₹4,85,000"""
    if price >= 10_00_000:
        lakhs = price / 1_00_000
        return f"₹{lakhs:.2f} Lakh"
    s = f"{price:,}"
    return f"₹{s}"