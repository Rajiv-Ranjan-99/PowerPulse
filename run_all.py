"""
Simple runner to execute all 7 PowerPulse scripts in order.
Usage: python run_all.py
"""

import subprocess
import sys

SCRIPTS = [
    "step01_eda.py",
    "step02_features_pipeline.py",
    "step03_regression.py",
    "step04_trees_bagging.py",
    "step05_boosting.py",
    "step06_ann_mlp.py",
    "step07_evaluation.py",
]

for script in SCRIPTS:
    print(f"\n{'=' * 60}\nRunning {script}...\n{'=' * 60}")
    subprocess.run([sys.executable, script], check=True)

print("\nAll 7 steps finished! Check the outputs/ folder for tables, plots, and submission.csv.")
