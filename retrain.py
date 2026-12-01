"""
retrain.py
----------
Run this script ONCE to retrain the model from the CSV and save a fresh
LinearRegressionModel.pkl compatible with your current scikit-learn version.

Usage:
    python retrain.py
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Cleaned_Car_data.csv")
PKL_PATH  = os.path.join(BASE_DIR, "LinearRegressionModel.pkl")

print("=" * 50)
print("  Car Price Predictor — Model Retraining")
print("=" * 50)

# 1. Load data
df = pd.read_csv(DATA_PATH)
df["year"]       = df["year"].astype(int)
df["kms_driven"] = df["kms_driven"].astype(int)
print(f"\n✓ Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")

X = df[["name", "company", "year", "kms_driven", "fuel_type"]]
y = df["Price"]

# 2. Build OHE on entire dataset (all possible categories)
#    sparse_output=False needed for newer scipy versions
ohe = OneHotEncoder(sparse_output=False)
ohe.fit(X[["name", "company", "fuel_type"]])

column_trans = make_column_transformer(
    (OneHotEncoder(categories=ohe.categories_, sparse_output=False),
     ["name", "company", "fuel_type"]),
    remainder="passthrough",
)

# 3. Find best random_state (same logic as Quikr_Analysis.ipynb)
print("\nSearching best random_state (0–999) …")
scores = []
for i in range(1000):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.1, random_state=i)
    p = make_pipeline(column_trans, LinearRegression())
    p.fit(X_tr, y_tr)
    scores.append(r2_score(y_te, p.predict(X_te)))

best_state = int(np.argmax(scores))
best_score = scores[best_state]
print(f"✓ Best random_state = {best_state}  |  R² = {best_score:.4f}")

# 4. Train final model
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.1, random_state=best_state
)
pipe = make_pipeline(column_trans, LinearRegression())
pipe.fit(X_tr, y_tr)
final_score = r2_score(y_te, pipe.predict(X_te))
print(f"✓ Final model R² = {final_score:.4f}")

# 5. Smoke test
test = pd.DataFrame({
    "name":       ["Maruti Suzuki Swift"],
    "company":    ["Maruti"],
    "year":       [2019],
    "kms_driven": [45000],
    "fuel_type":  ["Petrol"],
})
pred = int(pipe.predict(test)[0])
print(f"✓ Smoke test — Maruti Swift 2019 → ₹{pred:,}")

# 6. Save
with open(PKL_PATH, "wb") as f:
    pickle.dump(pipe, f)
print(f"\n✅ Saved: {PKL_PATH}")
print("You can now run:  streamlit run app.py")