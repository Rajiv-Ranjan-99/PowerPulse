"""
Step 1: Exploratory Data Analysis (EDA)
Checks:
1. Missing values (gaps) and outliers
2. Skew of energy_mwh (raw vs log1p)
3. Energy per m2 by building_type
4. Non-linear temperature curve above ~22 C
5. Weekend energy drop for Office buildings
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import OUT_DIR, REG_TARGET, CLF_TARGET, load_data

train, test, _ = load_data()

# 1. Basic shape, missing values, and class balance
print("Train shape:", train.shape, "| Test shape:", test.shape)
print("\nMissing values in train:\n", train.isnull().sum()[train.isnull().sum() > 0])
print("\nMissing values in test:\n", test.isnull().sum()[test.isnull().sum() > 0])
print("\nPeak overload rate:", round(train[CLF_TARGET].mean(), 4))
print("Skew of raw energy_mwh:", round(train[REG_TARGET].skew(), 2))
print("Skew of log1p(energy_mwh):", round(np.log1p(train[REG_TARGET]).skew(), 2))

# Simple IQR outlier check on key numeric columns
print("\nIQR Outlier Counts (Train):")
for col in ["floor_area_m2", "avg_temp_c", "occupancy_pct", "energy_mwh"]:
    q1 = train[col].quantile(0.25)
    q3 = train[col].quantile(0.75)
    iqr = q3 - q1
    outliers = ((train[col] < q1 - 1.5 * iqr) | (train[col] > q3 + 1.5 * iqr)).sum()
    print(f"  {col:15s}: {outliers} outliers (min={train[col].min():.1f}, max={train[col].max():.1f})")

# Compute energy intensity (kWh per m2)
train["energy_per_m2"] = (train[REG_TARGET] * 1000) / train["floor_area_m2"]

# --- Plot 1: Skew of energy_mwh (raw vs log1p) ---
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(train[REG_TARGET], bins=40, kde=True, ax=axes[0])
axes[0].set_title(f"Raw energy_mwh (skew={train[REG_TARGET].skew():.2f})")

sns.histplot(np.log1p(train[REG_TARGET]), bins=40, kde=True, ax=axes[1], color="green")
axes[1].set_title(f"log1p(energy_mwh) (skew={np.log1p(train[REG_TARGET]).skew():.2f})")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "eda_01_energy_skew.png"), dpi=120)
plt.close()

# --- Plot 2: Energy per m2 by building type ---
order = train.groupby("building_type")["energy_per_m2"].median().sort_values(ascending=False).index
plt.figure(figsize=(8, 4.5))
sns.boxplot(data=train, x="building_type", y="energy_per_m2", order=order)
plt.title("Energy per m2 (kWh/m2) by Building Type")
plt.ylabel("kWh per m2")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "eda_02_energy_per_m2.png"), dpi=120)
plt.close()

# --- Plot 3: Temperature curve (non-linear above ~22 C) ---
temp_df = train.dropna(subset=["avg_temp_c"]).copy()
temp_df["temp_bin"] = temp_df["avg_temp_c"].round()
temp_curve = temp_df.groupby("temp_bin")["energy_per_m2"].mean()

plt.figure(figsize=(8, 4.5))
plt.plot(temp_curve.index, temp_curve.values, marker="o", color="red")
plt.axvline(22, color="blue", linestyle="--", label="22°C cooling threshold")
plt.title("Mean Energy per m2 vs Temperature (Non-linear above ~22°C)")
plt.xlabel("Average Temperature (°C)")
plt.ylabel("Mean Energy per m2 (kWh/m2)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "eda_03_temperature_curve.png"), dpi=120)
plt.close()

# --- Plot 4: Weekends for Offices vs other building types ---
plt.figure(figsize=(9, 4.5))
sns.barplot(data=train, x="building_type", y=REG_TARGET, hue="day_type",
            hue_order=["Weekday", "Saturday", "Sunday"], order=order)
plt.title("Mean Daily Energy (MWh): Weekday vs Weekend by Building Type")
plt.ylabel("Mean energy_mwh")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "eda_04_weekend_offices.png"), dpi=120)
plt.close()

print("\nEDA complete! Plots saved in:", OUT_DIR)
