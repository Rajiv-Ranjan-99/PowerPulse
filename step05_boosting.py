"""
Step 5: Boosting — AdaBoost & XGBoost (Both Targets)
- AdaBoost Regressor & Classifier tuned with 5-fold GridSearchCV
- XGBoost Regressor & Classifier tuned with 5-fold CV and early stopping
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from xgboost import XGBClassifier, XGBRegressor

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
from step02_features_pipeline import add_features, make_pipeline, make_preprocessor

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
y_reg_all_log = np.log1p(y_reg)

print("=== STEP 5: ADABOOST & XGBOOST ===")

# =====================================================================
# 1. ADABOOST (5-FOLD GRIDSEARCHCV)
# =====================================================================
ada_reg_grid = GridSearchCV(
    make_pipeline(AdaBoostRegressor(random_state=RANDOM_STATE), scale=False),
    param_grid={"model__n_estimators": [100, 200], "model__learning_rate": [0.1, 0.3]},
    cv=5,
    scoring="r2",
    n_jobs=-1,
)
ada_reg_grid.fit(X_tr, y_reg_tr_log)
best_ada_reg = ada_reg_grid.best_estimator_
pred_val = np.clip(np.expm1(best_ada_reg.predict(X_val)), 0, None)
pred_test = np.clip(np.expm1(best_ada_reg.predict(X_test)), 0, None)
cv_r2 = cross_val_score(best_ada_reg, X, y_reg_all_log, cv=5, scoring="r2")

m = reg_metrics(y_reg_val, pred_val)
save_result_row("reg_results.csv", {"Model": "AdaBoost Regressor", **m, "CV_R2_Mean": cv_r2.mean(), "CV_R2_Std": cv_r2.std()})
save_prediction_col("val_preds_reg.csv", "AdaBoost Regressor", pred_val)
save_prediction_col("test_preds_reg.csv", "AdaBoost Regressor", pred_test)
print(f"  [REG] AdaBoost  | R2={m['R2']:.4f} | RMSE={m['RMSE']:.3f} | Best={ada_reg_grid.best_params_}")

ada_clf_grid = GridSearchCV(
    make_pipeline(AdaBoostClassifier(random_state=RANDOM_STATE), scale=False),
    param_grid={"model__n_estimators": [100, 200], "model__learning_rate": [0.1, 0.5]},
    cv=5,
    scoring="roc_auc",
    n_jobs=-1,
)
ada_clf_grid.fit(X_tr, y_clf_tr)
best_ada_clf = ada_clf_grid.best_estimator_
prob_val = best_ada_clf.predict_proba(X_val)[:, 1]
prob_test = best_ada_clf.predict_proba(X_test)[:, 1]
cv_auc = cross_val_score(best_ada_clf, X, y_clf, cv=5, scoring="roc_auc")

mc = clf_metrics(y_clf_val, prob_val)
save_result_row("clf_results.csv", {"Model": "AdaBoost Classifier", **mc, "CV_AUC_Mean": cv_auc.mean(), "CV_AUC_Std": cv_auc.std()})
save_prediction_col("val_preds_clf.csv", "AdaBoost Classifier", prob_val)
save_prediction_col("test_preds_clf.csv", "AdaBoost Classifier", prob_test)
print(f"  [CLF] AdaBoost  | AUC={mc['ROC_AUC']:.4f} | F1={mc['F1']:.4f} | Best={ada_clf_grid.best_params_}")

# =====================================================================
# 2. XGBOOST WITH EARLY STOPPING & 5-FOLD CV
# =====================================================================
# Preprocess once for clean early-stopping eval_set
prep = make_preprocessor(scale=False)
X_tr_p = prep.fit_transform(X_tr)
X_val_p = prep.transform(X_val)
X_test_p = prep.transform(X_test)
feat_names = prep.get_feature_names_out()

# --- XGBoost Regressor (with early stopping) ---
xgb_reg = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    early_stopping_rounds=30,
    random_state=RANDOM_STATE,
)
xgb_reg.fit(X_tr_p, y_reg_tr_log, eval_set=[(X_val_p, y_reg_val_log)], verbose=False)
pred_val = np.clip(np.expm1(xgb_reg.predict(X_val_p)), 0, None)
pred_test = np.clip(np.expm1(xgb_reg.predict(X_test_p)), 0, None)

# 5-fold CV using the early-stopped number of trees
xgb_reg_cv = make_pipeline(
    XGBRegressor(
        n_estimators=xgb_reg.best_iteration + 1,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
    ),
    scale=False,
)
cv_r2 = cross_val_score(xgb_reg_cv, X, y_reg_all_log, cv=5, scoring="r2")

m = reg_metrics(y_reg_val, pred_val)
save_result_row("reg_results.csv", {"Model": "XGBoost Regressor", **m, "CV_R2_Mean": cv_r2.mean(), "CV_R2_Std": cv_r2.std()})
save_prediction_col("val_preds_reg.csv", "XGBoost Regressor", pred_val)
save_prediction_col("test_preds_reg.csv", "XGBoost Regressor", pred_test)
print(f"  [REG] XGBoost   | R2={m['R2']:.4f} | RMSE={m['RMSE']:.3f} | best_iter={xgb_reg.best_iteration}")

# --- XGBoost Classifier (with early stopping) ---
xgb_clf = XGBClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    early_stopping_rounds=30,
    eval_metric="auc",
    random_state=RANDOM_STATE,
)
xgb_clf.fit(X_tr_p, y_clf_tr, eval_set=[(X_val_p, y_clf_val)], verbose=False)
prob_val = xgb_clf.predict_proba(X_val_p)[:, 1]
prob_test = xgb_clf.predict_proba(X_test_p)[:, 1]

xgb_clf_cv = make_pipeline(
    XGBClassifier(
        n_estimators=xgb_clf.best_iteration + 1,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="auc",
        random_state=RANDOM_STATE,
    ),
    scale=False,
)
cv_auc = cross_val_score(xgb_clf_cv, X, y_clf, cv=5, scoring="roc_auc")

mc = clf_metrics(y_clf_val, prob_val)
save_result_row("clf_results.csv", {"Model": "XGBoost Classifier", **mc, "CV_AUC_Mean": cv_auc.mean(), "CV_AUC_Std": cv_auc.std()})
save_prediction_col("val_preds_clf.csv", "XGBoost Classifier", prob_val)
save_prediction_col("test_preds_clf.csv", "XGBoost Classifier", prob_test)
print(f"  [CLF] XGBoost   | AUC={mc['ROC_AUC']:.4f} | F1={mc['F1']:.4f} | best_iter={xgb_clf.best_iteration}")

# Plot XGBoost feature importance
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, model, title in [
    (axes[0], xgb_reg, "XGBoost Regressor — Top 12 Features"),
    (axes[1], xgb_clf, "XGBoost Classifier — Top 12 Features"),
]:
    imp = pd.Series(model.feature_importances_, index=feat_names)
    imp.sort_values(ascending=False).head(12).iloc[::-1].plot(kind="barh", ax=ax, color="teal")
    ax.set_title(title)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "step05_xgb_feature_importance.png"), dpi=120)
plt.close()
