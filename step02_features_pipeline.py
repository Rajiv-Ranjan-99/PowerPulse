"""
Step 2: Feature Engineering & Single Preprocessing Pipeline
Creates domain features:
- cooling_degrees: max(0, avg_temp_c - 22)
- building_age: 2025 - year_built
- is_weekend & weekend_x_building_type
- area_per_floor & occupied_area_m2 (building intensity proxies)
And combines imputation, scaling, and one-hot encoding in one sklearn Pipeline.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from config import CLF_TARGET, REG_TARGET, load_data

NUM_COLS = [
    "floor_area_m2",
    "log_floor_area",
    "year_built",
    "building_age",
    "floors",
    "area_per_floor",
    "occupancy_pct",
    "occupied_area_m2",
    "month",
    "avg_temp_c",
    "cooling_degrees",
    "cooling_degrees_sq",
    "humidity_pct",
    "solar_panels",
    "led_lighting_pct",
    "ev_chargers",
    "is_weekend",
]

CAT_COLS = [
    "building_type",
    "city",
    "day_type",
    "hvac_type",
    "insulation",
    "weekend_x_building_type",
]


def add_features(df):
    """Add simple, domain-driven features to a copy of the dataframe."""
    df = df.copy()

    # Fill missing avg_temp_c temporarily with median for derived temp features
    # (SimpleImputer inside the Pipeline also handles any remaining NaNs safely)
    temp_filled = df["avg_temp_c"].fillna(df["avg_temp_c"].median())

    # Cooling degrees above 22 C (captures non-linear AC load)
    df["cooling_degrees"] = np.maximum(0.0, temp_filled - 22.0)
    df["cooling_degrees_sq"] = df["cooling_degrees"] ** 2

    # Building age and area/occupancy intensity features
    df["building_age"] = 2025 - df["year_built"]
    df["log_floor_area"] = np.log1p(df["floor_area_m2"])
    df["area_per_floor"] = df["floor_area_m2"] / df["floors"]
    df["occupied_area_m2"] = df["floor_area_m2"] * (df["occupancy_pct"] / 100.0)

    # Weekend flag and weekend x building_type interaction
    df["is_weekend"] = (df["day_type"] != "Weekday").astype(int)
    wknd_str = np.where(df["is_weekend"] == 1, "Weekend", "Weekday")
    df["weekend_x_building_type"] = df["building_type"] + "_" + wknd_str

    return df


def make_preprocessor(scale=True, poly_degree=None):
    """Return a single ColumnTransformer for numeric + categorical columns."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if poly_degree is not None:
        num_steps.append(("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)))
    if scale:
        num_steps.append(("scale", StandardScaler()))

    cat_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUM_COLS),
            ("cat", Pipeline(cat_steps), CAT_COLS),
        ]
    )
    return preprocessor


def make_pipeline(model, scale=True, poly_degree=None):
    """Wrap preprocessing and model into ONE sklearn Pipeline."""
    return Pipeline(
        steps=[
            ("prep", make_preprocessor(scale=scale, poly_degree=poly_degree)),
            ("model", model),
        ]
    )


if __name__ == "__main__":
    train, test, _ = load_data()
    X_train = add_features(train)
    X_test = add_features(test)

    prep = make_preprocessor(scale=True)
    X_tr_out = prep.fit_transform(X_train)
    X_te_out = prep.transform(X_test)

    print("Original columns:", train.shape[1] - 3)
    print("Engineered feature matrix (train):", X_tr_out.shape)
    print("Engineered feature matrix (test) :", X_te_out.shape)
    print("Any NaNs left?", np.isnan(X_tr_out).any(), np.isnan(X_te_out).any())
