"""
Step 6: Artificial Neural Network (Keras Sequential MLP)
- Scaled inputs via make_preprocessor(scale=True)
- Simple 3-layer Dense network for both targets
- EarlyStopping callback + learning curve plots (train vs val loss)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from config import (
    CLF_TARGET,
    OUT_DIR,
    RANDOM_STATE,
    REG_TARGET,
    clf_metrics,
    load_data,
    reg_metrics,
    save_prediction_col,
    save_result_row,
)
from step02_features_pipeline import add_features, make_preprocessor

# Set seeds for reproducibility
np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

train, test, _ = load_data()
X = add_features(train)
X_test = add_features(test)
y_reg = train[REG_TARGET].values
y_clf = train[CLF_TARGET].values

X_tr, X_val, y_reg_tr, y_reg_val, y_clf_tr, y_clf_val = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=RANDOM_STATE, stratify=y_clf
)
y_reg_tr_log = np.log1p(y_reg_tr)
y_reg_val_log = np.log1p(y_reg_val)

# Neural networks require scaled numeric inputs
prep = make_preprocessor(scale=True)
X_tr_s = prep.fit_transform(X_tr)
X_val_s = prep.transform(X_val)
X_test_s = prep.transform(X_test)
n_features = X_tr_s.shape[1]

print("=== STEP 6: KERAS MLP (REGRESSION & CLASSIFICATION) ===")

# =====================================================================
# 1. KERAS MLP REGRESSOR (predicts log1p(energy_mwh))
# =====================================================================
reg_net = keras.Sequential([
    layers.Input(shape=(n_features,)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(32, activation="relu"),
    layers.Dense(1),  # Linear output for regression
])
reg_net.compile(optimizer="adam", loss="mse")

early_stop_reg = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=10, restore_best_weights=True
)
hist_reg = reg_net.fit(
    X_tr_s, y_reg_tr_log,
    validation_data=(X_val_s, y_reg_val_log),
    epochs=100,
    batch_size=32,
    callbacks=[early_stop_reg],
    verbose=0,
)

pred_val = np.clip(np.expm1(reg_net.predict(X_val_s, verbose=0).ravel()), 0, None)
pred_test = np.clip(np.expm1(reg_net.predict(X_test_s, verbose=0).ravel()), 0, None)

m = reg_metrics(y_reg_val, pred_val)
save_result_row("reg_results.csv", {"Model": "Keras MLP Regressor", **m, "CV_R2_Mean": m["R2"], "CV_R2_Std": 0.0})
save_prediction_col("val_preds_reg.csv", "Keras MLP Regressor", pred_val)
save_prediction_col("test_preds_reg.csv", "Keras MLP Regressor", pred_test)
print(f"  [REG] Keras MLP | R2={m['R2']:.4f} | RMSE={m['RMSE']:.3f} | Epochs={len(hist_reg.history['loss'])}")

# =====================================================================
# 2. KERAS MLP CLASSIFIER (predicts peak_overload probability)
# =====================================================================
clf_net = keras.Sequential([
    layers.Input(shape=(n_features,)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="sigmoid"),  # Sigmoid output for probability
])
clf_net.compile(optimizer="adam", loss="binary_crossentropy", metrics=["AUC"])

early_stop_clf = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=10, restore_best_weights=True
)
hist_clf = clf_net.fit(
    X_tr_s, y_clf_tr,
    validation_data=(X_val_s, y_clf_val),
    epochs=100,
    batch_size=32,
    callbacks=[early_stop_clf],
    verbose=0,
)

prob_val = clf_net.predict(X_val_s, verbose=0).ravel()
prob_test = clf_net.predict(X_test_s, verbose=0).ravel()

mc = clf_metrics(y_clf_val, prob_val)
save_result_row("clf_results.csv", {"Model": "Keras MLP Classifier", **mc, "CV_AUC_Mean": mc["ROC_AUC"], "CV_AUC_Std": 0.0})
save_prediction_col("val_preds_clf.csv", "Keras MLP Classifier", prob_val)
save_prediction_col("test_preds_clf.csv", "Keras MLP Classifier", prob_test)
print(f"  [CLF] Keras MLP | AUC={mc['ROC_AUC']:.4f} | F1={mc['F1']:.4f} | Epochs={len(hist_clf.history['loss'])}")

# =====================================================================
# 3. PLOT LEARNING CURVES
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(hist_reg.history["loss"], label="Train Loss")
axes[0].plot(hist_reg.history["val_loss"], label="Val Loss")
axes[0].set_title("Keras MLP Regressor — Learning Curve")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("MSE (log1p scale)")
axes[0].legend()

axes[1].plot(hist_clf.history["loss"], label="Train Loss")
axes[1].plot(hist_clf.history["val_loss"], label="Val Loss")
axes[1].set_title("Keras MLP Classifier — Learning Curve")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Binary Cross-Entropy Loss")
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "step06_keras_learning_curves.png"), dpi=120)
plt.close()
