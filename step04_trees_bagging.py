"""
Step 4: Decision Trees, Bagging & Random Forest (Both Targets)
- Depth-tuned Decision Tree (with plot of top 3 splits)
- Bagging Regressor & Classifier (with OOB score)
- Random Forest Regressor & Classifier (with OOB score + feature importance plot)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import (
    BaggingClassifier,
    BaggingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, plot_tree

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

train, test, _ = load_data()
X = add_features(train)
X_test = add_features(test)
y_reg = train[REG_TARGET].values
y_clf = train[CLF_TARGET].values

X_tr, X_val, y_reg_tr, y_reg_val, y_clf_tr, y_clf_val = train_test_split(
    X, y_reg, y_clf, test_size=0.2, random_state=RANDOM_STATE, stratify=y_clf
)
y_reg_tr_log = np.log1p(y_reg_tr)
y_reg_all_log = np.log1p(y_reg)

# =====================================================================
# 1. DEPTH-TUNED DECISION TREE (BOTH TARGETS) + TOP SPLITS PLOT
# =====================================================================
print("=== STEP 4: DECISION TREES, BAGGING & RANDOM FOREST ===")

dt_reg_grid = GridSearchCV(
    make_pipeline(DecisionTreeRegressor(random_state=RANDOM_STATE), scale=False),
    param_grid={"model__max_depth": [4, 6, 8, 10, 12]},
    cv=5,
    scoring="r2",
)
dt_reg_grid.fit(X_tr, y_reg_tr_log)
best_dt_reg = dt_reg_grid.best_estimator_
pred_val = np.clip(np.expm1(best_dt_reg.predict(X_val)), 0, None)
pred_test = np.clip(np.expm1(best_dt_reg.predict(X_test)), 0, None)
cv_r2 = cross_val_score(best_dt_reg, X, y_reg_all_log, cv=5, scoring="r2")

m = reg_metrics(y_reg_val, pred_val)
save_result_row("reg_results.csv", {"Model": "Decision Tree (tuned)", **m, "CV_R2_Mean": cv_r2.mean(), "CV_R2_Std": cv_r2.std()})
save_prediction_col("val_preds_reg.csv", "Decision Tree (tuned)", pred_val)
save_prediction_col("test_preds_reg.csv", "Decision Tree (tuned)", pred_test)
print(f"  [REG] Decision Tree (depth={dt_reg_grid.best_params_['model__max_depth']}) | R2={m['R2']:.4f} | RMSE={m['RMSE']:.3f}")

# Plot top 3 splits of the regression tree
feat_names = best_dt_reg.named_steps["prep"].get_feature_names_out()
plt.figure(figsize=(16, 7))
plot_tree(best_dt_reg.named_steps["model"], feature_names=feat_names, max_depth=3, filled=True, fontsize=8)
plt.title("Decision Tree Regressor (log1p energy_mwh) — Top 3 Splits")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "step04_tree_reg_splits.png"), dpi=120)
plt.close()

dt_clf_grid = GridSearchCV(
    make_pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE), scale=False),
    param_grid={"model__max_depth": [4, 6, 8, 10]},
    cv=5,
    scoring="roc_auc",
)
dt_clf_grid.fit(X_tr, y_clf_tr)
best_dt_clf = dt_clf_grid.best_estimator_
prob_val = best_dt_clf.predict_proba(X_val)[:, 1]
prob_test = best_dt_clf.predict_proba(X_test)[:, 1]
cv_auc = cross_val_score(best_dt_clf, X, y_clf, cv=5, scoring="roc_auc")

mc = clf_metrics(y_clf_val, prob_val)
save_result_row("clf_results.csv", {"Model": "Decision Tree (tuned)", **mc, "CV_AUC_Mean": cv_auc.mean(), "CV_AUC_Std": cv_auc.std()})
save_prediction_col("val_preds_clf.csv", "Decision Tree (tuned)", prob_val)
save_prediction_col("test_preds_clf.csv", "Decision Tree (tuned)", prob_test)
print(f"  [CLF] Decision Tree (depth={dt_clf_grid.best_params_['model__max_depth']}) | AUC={mc['ROC_AUC']:.4f} | F1={mc['F1']:.4f}")

# =====================================================================
# 2. BAGGING (WITH OOB SCORE)
# =====================================================================
bag_reg = make_pipeline(
    BaggingRegressor(n_estimators=100, oob_score=True, random_state=RANDOM_STATE, n_jobs=-1),
    scale=False,
)
bag_reg.fit(X_tr, y_reg_tr_log)
pred_val = np.clip(np.expm1(bag_reg.predict(X_val)), 0, None)
pred_test = np.clip(np.expm1(bag_reg.predict(X_test)), 0, None)
cv_r2 = cross_val_score(bag_reg, X, y_reg_all_log, cv=5, scoring="r2")

m = reg_metrics(y_reg_val, pred_val)
save_result_row("reg_results.csv", {"Model": "Bagging Regressor", **m, "CV_R2_Mean": cv_r2.mean(), "CV_R2_Std": cv_r2.std()})
save_prediction_col("val_preds_reg.csv", "Bagging Regressor", pred_val)
save_prediction_col("test_preds_reg.csv", "Bagging Regressor", pred_test)
print(f"  [REG] Bagging Regressor   | R2={m['R2']:.4f} | OOB R2(log)={bag_reg.named_steps['model'].oob_score_:.4f}")

bag_clf = make_pipeline(
    BaggingClassifier(n_estimators=100, oob_score=True, random_state=RANDOM_STATE, n_jobs=-1),
    scale=False,
)
bag_clf.fit(X_tr, y_clf_tr)
prob_val = bag_clf.predict_proba(X_val)[:, 1]
prob_test = bag_clf.predict_proba(X_test)[:, 1]
cv_auc = cross_val_score(bag_clf, X, y_clf, cv=5, scoring="roc_auc")

mc = clf_metrics(y_clf_val, prob_val)
save_result_row("clf_results.csv", {"Model": "Bagging Classifier", **mc, "CV_AUC_Mean": cv_auc.mean(), "CV_AUC_Std": cv_auc.std()})
save_prediction_col("val_preds_clf.csv", "Bagging Classifier", prob_val)
save_prediction_col("test_preds_clf.csv", "Bagging Classifier", prob_test)
print(f"  [CLF] Bagging Classifier  | AUC={mc['ROC_AUC']:.4f} | OOB Acc={bag_clf.named_steps['model'].oob_score_:.4f}")

# =====================================================================
# 3. RANDOM FOREST (WITH OOB SCORE + FEATURE IMPORTANCE)
# =====================================================================
rf_reg = make_pipeline(
    RandomForestRegressor(n_estimators=200, max_depth=15, oob_score=True, random_state=RANDOM_STATE, n_jobs=-1),
    scale=False,
)
rf_reg.fit(X_tr, y_reg_tr_log)
pred_val = np.clip(np.expm1(rf_reg.predict(X_val)), 0, None)
pred_test = np.clip(np.expm1(rf_reg.predict(X_test)), 0, None)
cv_r2 = cross_val_score(rf_reg, X, y_reg_all_log, cv=5, scoring="r2")

m = reg_metrics(y_reg_val, pred_val)
save_result_row("reg_results.csv", {"Model": "Random Forest Regressor", **m, "CV_R2_Mean": cv_r2.mean(), "CV_R2_Std": cv_r2.std()})
save_prediction_col("val_preds_reg.csv", "Random Forest Regressor", pred_val)
save_prediction_col("test_preds_reg.csv", "Random Forest Regressor", pred_test)
print(f"  [REG] Random Forest       | R2={m['R2']:.4f} | OOB R2(log)={rf_reg.named_steps['model'].oob_score_:.4f}")

rf_clf = make_pipeline(
    RandomForestClassifier(n_estimators=200, max_depth=12, oob_score=True, random_state=RANDOM_STATE, n_jobs=-1),
    scale=False,
)
rf_clf.fit(X_tr, y_clf_tr)
prob_val = rf_clf.predict_proba(X_val)[:, 1]
prob_test = rf_clf.predict_proba(X_test)[:, 1]
cv_auc = cross_val_score(rf_clf, X, y_clf, cv=5, scoring="roc_auc")

mc = clf_metrics(y_clf_val, prob_val)
save_result_row("clf_results.csv", {"Model": "Random Forest Classifier", **mc, "CV_AUC_Mean": cv_auc.mean(), "CV_AUC_Std": cv_auc.std()})
save_prediction_col("val_preds_clf.csv", "Random Forest Classifier", prob_val)
save_prediction_col("test_preds_clf.csv", "Random Forest Classifier", prob_test)
print(f"  [CLF] Random Forest       | AUC={mc['ROC_AUC']:.4f} | OOB Acc={rf_clf.named_steps['model'].oob_score_:.4f}")

# Plot top 12 RF feature importances for both targets
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, pipe, title in [
    (axes[0], rf_reg, "Random Forest Regressor — Top 12 Features"),
    (axes[1], rf_clf, "Random Forest Classifier — Top 12 Features"),
]:
    names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(pipe.named_steps["model"].feature_importances_, index=names)
    imp.sort_values(ascending=False).head(12).iloc[::-1].plot(kind="barh", ax=ax)
    ax.set_title(title)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "step04_rf_feature_importance.png"), dpi=120)
plt.close()
