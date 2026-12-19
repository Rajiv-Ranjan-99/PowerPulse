"""
Step 3: Regression Family & Logistic Regression
- Regression (energy_mwh): Linear, Polynomial (deg 2), Ridge, Lasso, ElasticNet
  comparing RAW target vs LOG target (np.log1p / np.expm1) + reading coefficients.
- Classification (peak_overload): Logistic Regression.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import (
    ElasticNetCV,
    LassoCV,
    LinearRegression,
    LogisticRegression,
    Ridge,
    RidgeCV,
)
from sklearn.model_selection import cross_val_score, train_test_split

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
from step02_features_pipeline import add_features, make_pipeline

# 1. Load data & engineer features
train, test, _ = load_data()
X = add_features(train)
X_test = add_features(test)
y_reg = train[REG_TARGET].values
y_clf = train[CLF_TARGET].values

# Same 80/20 split across all steps so models are directly comparable
X_tr, X_val, y_reg_tr, y_reg_val, y_clf_tr, y_clf_val = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=RANDOM_STATE, stratify=y_clf
)

# Log-transformed target for skewed energy_mwh
y_reg_tr_log = np.log1p(y_reg_tr)
y_reg_all_log = np.log1p(y_reg)

# 2. Regression models: compare Raw vs Log1p target
reg_models = {
    "Linear": make_pipeline(LinearRegression(), scale=True),
    "Poly2 + Ridge": make_pipeline(Ridge(alpha=10.0), scale=True, poly_degree=2),
    "Ridge": make_pipeline(RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0]), scale=True),
    "Lasso": make_pipeline(LassoCV(cv=5, random_state=RANDOM_STATE, max_iter=5000), scale=True),
    "ElasticNet": make_pipeline(
        ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], cv=5, random_state=RANDOM_STATE, max_iter=5000),
        scale=True,
    ),
}

print("=== STEP 3: REGRESSION (RAW vs LOG1P TARGET) ===")
for name, pipe in reg_models.items():
    # --- A. Raw target ---
    pipe.fit(X_tr, y_reg_tr)
    pred_val = np.clip(pipe.predict(X_val), 0, None)
    pred_test = np.clip(pipe.predict(X_test), 0, None)
    cv_scores = cross_val_score(pipe, X, y_reg, cv=5, scoring="r2")

    m = reg_metrics(y_reg_val, pred_val)
    label = f"{name} (raw)"
    save_result_row(
        "reg_results.csv",
        {"Model": label, **m, "CV_R2_Mean": cv_scores.mean(), "CV_R2_Std": cv_scores.std()},
    )
    save_prediction_col("val_preds_reg.csv", label, pred_val)
    save_prediction_col("test_preds_reg.csv", label, pred_test)
    print(f"  {label:24s} | R2={m['R2']:.4f} | RMSE={m['RMSE']:.3f} | CV={cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

    # --- B. Log target (np.log1p -> np.expm1) ---
    pipe.fit(X_tr, y_reg_tr_log)
    pred_val_log = np.clip(np.expm1(pipe.predict(X_val)), 0, None)
    pred_test_log = np.clip(np.expm1(pipe.predict(X_test)), 0, None)
    cv_scores_log = cross_val_score(pipe, X, y_reg_all_log, cv=5, scoring="r2")

    m_log = reg_metrics(y_reg_val, pred_val_log)
    label_log = f"{name} (log1p)"
    save_result_row(
        "reg_results.csv",
        {"Model": label_log, **m_log, "CV_R2_Mean": cv_scores_log.mean(), "CV_R2_Std": cv_scores_log.std()},
    )
    save_prediction_col("val_preds_reg.csv", label_log, pred_val_log)
    save_prediction_col("test_preds_reg.csv", label_log, pred_test_log)
    print(f"  {label_log:24s} | R2={m_log['R2']:.4f} | RMSE={m_log['RMSE']:.3f} | CV(log)={cv_scores_log.mean():.4f} +/- {cv_scores_log.std():.4f}")

# 3. Read & plot top coefficients from Ridge (log1p)
ridge_pipe = make_pipeline(RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0]), scale=True)
ridge_pipe.fit(X_tr, y_reg_tr_log)
feat_names = ridge_pipe.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(ridge_pipe.named_steps["model"].coef_, index=feat_names)
top_coefs = coefs.reindex(coefs.abs().sort_values(ascending=False).head(15).index)

print("\nTop 10 Ridge (log1p) Coefficients:")
print(top_coefs.head(10).round(4))

plt.figure(figsize=(8, 5))
top_coefs.iloc[::-1].plot(kind="barh", color=["red" if c > 0 else "blue" for c in top_coefs.iloc[::-1]])
plt.title("Top 15 Standardized Coefficients — Ridge (log1p energy_mwh)")
plt.axvline(0, color="black", linewidth=0.8)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "step03_ridge_coefficients.png"), dpi=120)
plt.close()

# 4. Classification: Logistic Regression for peak_overload
print("\n=== STEP 3: LOGISTIC REGRESSION (PEAK OVERLOAD) ===")
logreg = make_pipeline(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), scale=True)
logreg.fit(X_tr, y_clf_tr)
prob_val = logreg.predict_proba(X_val)[:, 1]
prob_test = logreg.predict_proba(X_test)[:, 1]
cv_auc = cross_val_score(logreg, X, y_clf, cv=5, scoring="roc_auc")

mc = clf_metrics(y_clf_val, prob_val)
save_result_row(
    "clf_results.csv",
    {"Model": "Logistic Regression", **mc, "CV_AUC_Mean": cv_auc.mean(), "CV_AUC_Std": cv_auc.std()},
)
save_prediction_col("val_preds_clf.csv", "Logistic Regression", prob_val)
save_prediction_col("test_preds_clf.csv", "Logistic Regression", prob_test)
print(f"  Logistic Regression      | AUC={mc['ROC_AUC']:.4f} | F1={mc['F1']:.4f} | CV_AUC={cv_auc.mean():.4f} +/- {cv_auc.std():.4f}")
