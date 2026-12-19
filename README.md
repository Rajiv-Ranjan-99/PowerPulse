# PowerPulse — Simple 7-Step Implementation (Viva-Friendly)

Clean, beginner-friendly implementation of the 7-step PowerPulse model ladder using only core course libraries (`numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `xgboost`, `tensorflow.keras`).

## Files

| File | Purpose |
|---|---|
| `config.py` | Data loader, metric functions (`RMSE`, `MAE`, `R²`, `AUC`, `Leaderboard Score`), CSV savers |
| `step01_eda.py` | Missing values, IQR outliers, skew of `energy_mwh`, energy per m², temperature curve (>22 °C), weekend drop for offices |
| `step02_features_pipeline.py` | Plain `add_features(df)` function (`cooling_degrees`, `building_age`, `weekend_x_building_type`, intensity proxies) + one `Pipeline` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) |
| `step03_regression.py` | Linear, Poly2+Ridge, Ridge, Lasso, ElasticNet (raw vs `log1p` target + Ridge coefficients) & Logistic Regression |
| `step04_trees_bagging.py` | Depth-tuned Decision Tree (with top-3-splits plot), Bagging & Random Forest (with OOB score + feature importance) |
| `step05_boosting.py` | AdaBoost (5-fold `GridSearchCV`) & XGBoost (5-fold CV + early stopping) for both targets |
| `step06_ann_mlp.py` | 3-layer Keras `Sequential` MLP with `EarlyStopping` and train/val loss learning curves |
| `step07_evaluation.py` | Combined comparison tables, ROC curves, residual plot, evening-before warning threshold (`3*FN + 1*FP` cost), confusion matrix & `outputs/submission.csv` |
| `run_all.py` | Runs Steps 1–7 in order |

## How to Run

```bash
cd PowerPulseImplementation
python run_all.py
```

Or run any step individually (e.g., `python step01_eda.py`).
