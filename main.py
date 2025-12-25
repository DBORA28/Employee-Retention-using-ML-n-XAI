# main.py
"""
Master pipeline runner for the HR Attrition Explainability project.
Sequentially executes:
0. smote_generator.py   <-- Added
1. preprocess.py
2. engineered_features.py
3. train_model.py
4. model_enhancements.py
5. explain.py

Each step checks its required files and skips reruns if artifacts already exist.
"""

import os
import subprocess

def run_step(script, desc):
    print(f"\n{'='*60}\nRunning {desc} ({script})...\n{'='*60}")
    result = subprocess.run(["python", script], capture_output=True, text=True)
    if result.returncode == 0:
        print(f"{desc} completed successfully.\n")
    else:
        print(f"{desc} failed.\nError:\n{result.stderr}")
        raise SystemExit(1)

def main():
    artifacts = "artifacts"
    os.makedirs(artifacts, exist_ok=True)

    #  Step 0: SMOTE synthetic generation (added)
    run_step("smote_generator.py", "SMOTE Oversampling & Synthetic Dataset Creation")

    steps = [
        ("preprocess.py", "Data Preprocessing"),
        ("engineered_features.py", "Feature Engineering"),
        ("train_model.py", "Model Training and Fairness Evaluation"),
        ("model_enhancements.py", "Enhanced Modeling and Comparison"),
        ("explain.py", "Explainability and Interpretability"),
    ]

    for script, desc in steps:
        run_step(script, desc)

    print("\nPipeline complete! Check the `artifacts/` folder for outputs:")
    print("- cleaned_df.csv: Preprocessed dataset")
    print("- engineered_hr.csv: Engineered features dataset")
    print("- xgboost_final.joblib: Trained model")
    print("- best_model.joblib: Best model (stacking or CatBoost)")
    print("- plots/: SHAP, LIME, PDP, and ELI5 explanations")
    print("- model_comparison.csv: Performance comparison")
    print("\nAll stages executed successfully!")

if __name__ == "__main__":
    main()
