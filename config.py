"""
Shared constants and simple helper functions for PowerPulse.
Kept intentionally minimal and easy to explain in a viva.
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

# Paths
DATA_DIR = "data"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

RANDOM_STATE = 42
REG_TARGET = "energy_mwh"
CLF_TARGET = "peak_overload"


def load_data():
    """Load train, test, and sample submission CSVs."""
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
    return train, test, sub


def reg_metrics(y_true, y_pred):
    """Return RMSE, MAE, and R2 for energy_mwh."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def clf_metrics(y_true, y_prob, threshold=0.5):
    """Return Accuracy, Precision, Recall, F1, ROC-AUC, and Gini."""
    y_pred = (y_prob >= threshold).astype(int)
    auc = roc_auc_score(y_true, y_prob)
    gini = max(0.0, 2 * auc - 1)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": auc,
        "Gini": gini,
    }


def leaderboard_score(r2, auc):
    """Leaderboard (0-100) = 50 * max(0, R2) + 50 * max(0, 2*AUC - 1)."""
    return 50 * max(0.0, r2) + 50 * max(0.0, 2 * auc - 1)


def save_result_row(csv_name, row_dict):
    """Save or update one model's metrics row in a plain CSV file."""
    path = os.path.join(OUT_DIR, csv_name)
    new_row = pd.DataFrame([row_dict])
    if os.path.exists(path):
        df = pd.read_csv(path)
        df = df[df["Model"] != row_dict["Model"]]
        df = pd.concat([df, new_row], ignore_index=True)
    else:
        df = new_row
    df.to_csv(path, index=False)


def save_prediction_col(csv_name, col_name, values):
    """Save one model's predictions as a column in a plain CSV file."""
    path = os.path.join(OUT_DIR, csv_name)
    if os.path.exists(path):
        df = pd.read_csv(path)
    else:
        df = pd.DataFrame()
    df[col_name] = values
    df.to_csv(path, index=False)
