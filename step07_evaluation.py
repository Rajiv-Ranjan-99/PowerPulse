"""
Step 7: Model Comparison Table, Plots, Warning Threshold & Final Submission
- Prints & saves complete Regression & Classification tables + Leaderboard Score
- Plots ROC curves, Confusion Matrix, Residual Plot, and Threshold Tradeoff
- Chooses evening-before overload warning threshold
- Creates verified outputs/submission.csv
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split

from config import (
    CLF_TARGET,
    OUT_DIR,
    RANDOM_STATE,
    REG_TARGET,
    clf_metrics,
    leaderboard_score,
    load_data,
)

# Recreate the exact same validation split used in Steps 3-6
train, test, sample_sub = load_data()
_, _, _, y_reg_val, _, y_clf_val = train_test_split(
    train, train[REG_TARGET].values, train[CLF_TARGET].values,
    test_size=0.2, random_state=RANDOM_STATE, stratify=train[CLF_TARGET].values
)

# 1. Load saved metric tables and predictions
reg_table = pd.read_csv(os.path.join(OUT_DIR, "reg_results.csv")).sort_values("R2", ascending=False)
clf_table = pd.read_csv(os.path.join(OUT_DIR, "clf_results.csv")).sort_values("ROC_AUC", ascending=False)
val_reg = pd.read_csv(os.path.join(OUT_DIR, "val_preds_reg.csv"))
val_clf = pd.read_csv(os.path.join(OUT_DIR, "val_preds_clf.csv"))
test_reg = pd.read_csv(os.path.join(OUT_DIR, "test_preds_reg.csv"))
test_clf = pd.read_csv(os.path.join(OUT_DIR, "test_preds_clf.csv"))

print("=== REGRESSION MODEL COMPARISON (energy_mwh) ===")
print(reg_table.round(4).to_string(index=False))

print("\n=== CLASSIFICATION MODEL COMPARISON (peak_overload) ===")
print(clf_table.round(4).to_string(index=False))

best_reg_name = reg_table.iloc[0]["Model"]
best_clf_name = clf_table.iloc[0]["Model"]
best_r2 = reg_table.iloc[0]["R2"]
best_auc = clf_table.iloc[0]["ROC_AUC"]
lb = leaderboard_score(best_r2, best_auc)

print("\n=== BEST PAIRED SCORE ===")
print(f"  Best Regression     : {best_reg_name} (R2 = {best_r2:.4f})")
print(f"  Best Classification : {best_clf_name} (ROC-AUC = {best_auc:.4f})")
print(f"  Leaderboard Score   : {lb:.2f} / 100  (Baseline: 60.3 | Target: 67.9)")

# 2. Plot ROC Curves (top 5 classifiers)
plt.figure(figsize=(7, 5))
for name in clf_table["Model"].head(5):
    fpr, tpr, _ = roc_curve(y_clf_val, val_clf[name])
    auc_val = clf_table.loc[clf_table["Model"] == name, "ROC_AUC"].values[0]
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc_val:.3f})")
plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.title("ROC Curves — Peak Overload Models")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "step07_roc_curve.png"), dpi=120)
plt.close()

# 3. Residual Plot for best regression model
y_pred_best = val_reg[best_reg_name].values
residuals = y_reg_val - y_pred_best

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(y_reg_val, y_pred_best, alpha=0.35, s=15)
lim = max(y_reg_val.max(), y_pred_best.max())
axes[0].plot([0, lim], [0, lim], "r--")
axes[0].set_title(f"Actual vs Predicted ({best_reg_name})")
axes[0].set_xlabel("Actual energy_mwh")
axes[0].set_ylabel("Predicted energy_mwh")

axes[1].scatter(y_pred_best, residuals, alpha=0.35, s=15, color="green")
axes[1].axhline(0, color="red", linestyle="--")
axes[1].set_title("Residuals vs Predicted")
axes[1].set_xlabel("Predicted energy_mwh")
axes[1].set_ylabel("Residual (Actual - Predicted)")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "step07_residual_plot.png"), dpi=120)
plt.close()

# 4. Choose Evening-Before Overload Warning Threshold
# Missing an overload (FN) incurs grid penalties (~3x cost of a false warning FP)
y_prob_best = val_clf[best_clf_name].values
thresholds = np.arange(0.15, 0.86, 0.05)
rows = []
for t in thresholds:
    m = clf_metrics(y_clf_val, y_prob_best, threshold=t)
    tn, fp, fn, tp = confusion_matrix(y_clf_val, (y_prob_best >= t).astype(int)).ravel()
    cost = 3 * fn + 1 * fp  # Asymmetric penalty: FN is 3x more expensive than FP
    rows.append({"Threshold": round(t, 2), "Precision": m["Precision"], "Recall": m["Recall"], "F1": m["F1"], "Cost": cost})

thr_df = pd.DataFrame(rows)
best_thr = thr_df.loc[thr_df["Cost"].idxmin(), "Threshold"]

print(f"\n=== RECOMMENDED EVENING-BEFORE WARNING THRESHOLD: {best_thr:.2f} ===")
print("(Chosen by minimizing asymmetric cost = 3*FN + 1*FP to avoid grid penalties)")
print(classification_report(y_clf_val, (y_prob_best >= best_thr).astype(int), target_names=["No Overload", "Overload"]))

# Plot Threshold Tradeoff & Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(thr_df["Threshold"], thr_df["Precision"], marker="o", label="Precision")
axes[0].plot(thr_df["Threshold"], thr_df["Recall"], marker="o", label="Recall")
axes[0].plot(thr_df["Threshold"], thr_df["F1"], marker="o", label="F1")
axes[0].axvline(best_thr, color="red", linestyle="--", label=f"Chosen ({best_thr:.2f})")
axes[0].set_title("Precision / Recall / F1 vs Warning Threshold")
axes[0].set_xlabel("Probability Threshold")
axes[0].legend()

cm = confusion_matrix(y_clf_val, (y_prob_best >= best_thr).astype(int))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Overload", "Overload"],
            yticklabels=["No Overload", "Overload"], ax=axes[1])
axes[1].set_title(f"Confusion Matrix ({best_clf_name} @ {best_thr:.2f})")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "step07_threshold_and_cm.png"), dpi=120)
plt.close()

# 5. Save Final Submission CSV
submission = pd.DataFrame({
    "id": test["id"],
    REG_TARGET: test_reg[best_reg_name].values,
    CLF_TARGET: test_clf[best_clf_name].values,
})
sub_path = os.path.join(OUT_DIR, "submission.csv")
submission.to_csv(sub_path, index=False)
print(f"Saved final submission to {sub_path} ({len(submission)} rows)")
print(submission.head())
