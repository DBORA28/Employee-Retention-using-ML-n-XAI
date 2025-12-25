# model_enhancements.py
"""
Model enhancements & comparison:
- Loads artifacts/engineered_hr.csv
- Builds baseline XGBoost (uses sklearn-compatible wrapper)
- Trains CatBoost (if installed) with categorical feature support
- Optionally runs Optuna for CatBoost/XGBoost tuning (if optuna installed)
- Builds a stacking ensemble (XGB + CatBoost -> LogisticRegression meta)
- Evaluates each model (accuracy, precision, recall, f1, roc_auc)
- Saves best model to artifacts/best_model.joblib and a comparison CSV
"""
import os
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import json

ARTIFACT_DIR = "artifacts"
ENG_CSV = os.path.join(ARTIFACT_DIR, "engineered_hr.csv")
BEST_MODEL_PATH = os.path.join(ARTIFACT_DIR, "best_model.joblib")
METRIC_CSV = os.path.join(ARTIFACT_DIR, "model_comparison.csv")
RANDOM_STATE = 42

def load_engineered():
    if not os.path.exists(ENG_CSV):
        raise FileNotFoundError("Run engineered_features.py first to create artifacts/engineered_hr.csv")
    df = pd.read_csv(ENG_CSV)
    return df

def prepare_X_y(df):
    df = df.copy()
    # target
    if "Attrition" not in df.columns:
        raise RuntimeError("Attrition column not found in engineered dataset")
    y = df["Attrition"].astype(int)
    X = df.drop(columns=["Attrition"])

    # detect categorical features (strings / low cardinality)
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    low_card = [c for c in X.columns if (X[c].nunique() <= 10 and X[c].dtype in [np.int64, np.int32, np.int16])]
    # Avoid adding numeric low_card if they are truly numeric; keep only object types for cat
    cat_cols = [c for c in cat_cols]
    return X, y, cat_cols

def evaluate_model(name, model, X_test, y_test):
    y_prob = model.predict_proba(X_test)[:,1] if hasattr(model, "predict_proba") else model.decision_function(X_test)
    y_pred = (y_prob >= 0.5).astype(int)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)
    print(f"\n[{name}] acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f} auc={auc:.4f}")
    return {"model": name, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auc": auc}

def try_catboost_install():
    try:
        import catboost
        return True
    except Exception:
        return False

def main():
    df = load_engineered()
    X, y, cat_cols = prepare_X_y(df)

    # simple train-test split stratified
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.20, random_state=RANDOM_STATE)

    # Baseline: XGBoost (uses raw numeric array; if categorical present, encode with pandas.get_dummies for XGB)
    Xgb_model = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, subsample=0.9,
                              use_label_encoder=False, eval_metric="logloss", random_state=RANDOM_STATE)
    # For XGBoost we must one-hot categorical columns (simple)
    if len(cat_cols) > 0:
        X_train_xgb = pd.get_dummies(X_train, columns=cat_cols, drop_first=True)
        X_test_xgb = pd.get_dummies(X_test, columns=cat_cols, drop_first=True)
        # Align columns
        X_test_xgb = X_test_xgb.reindex(columns=X_train_xgb.columns, fill_value=0)
    else:
        X_train_xgb, X_test_xgb = X_train.values, X_test.values

    print("Training baseline XGBoost...")
    Xgb_model.fit(X_train_xgb, y_train)
    baseline_results = evaluate_model("XGBoost (baseline)", Xgb_model, X_test_xgb, y_test)

    results = [baseline_results]

    # Try CatBoost if installed
    if try_catboost_install():
        print("CatBoost detected — training CatBoostClassifier with categorical support...")
        from catboost import CatBoostClassifier, Pool
        cat_features_idx = [X.columns.get_loc(c) for c in cat_cols] if len(cat_cols)>0 else []
        cb = CatBoostClassifier(iterations=1000, learning_rate=0.05, depth=6, random_state=RANDOM_STATE,
                                eval_metric="AUC", verbose=100)
        # CatBoost accepts DataFrame + cat_feature names
        try:
            cb.fit(X_train, y_train, cat_features=cat_cols, eval_set=(X_test, y_test), early_stopping_rounds=50)
        except TypeError:
            # fallback if fit signature differs
            cb.fit(X_train.values, y_train.values)
        cb_res = evaluate_model("CatBoost", cb, X_test, y_test)
        results.append(cb_res)
    else:
        print("CatBoost not installed. To enable CatBoost install `pip install catboost`.")

    # Stacking ensemble: XGB (trained earlier) + CatBoost (if available) -> LogisticRegression
    estimators = [("xgb", Xgb_model)]
    if try_catboost_install():
        from catboost import CatBoostClassifier
        # train a smaller CatBoost for ensemble
        cb_small = CatBoostClassifier(iterations=200, learning_rate=0.05, depth=5, random_state=RANDOM_STATE, verbose=0)
        try:
            cb_small.fit(X_train, y_train, cat_features=cat_cols, eval_set=(X_test, y_test))
        except TypeError:
            cb_small.fit(X_train.values, y_train.values)
        estimators.append(("cat", cb_small))

    print("Building stacking ensemble (XGB [+ CatBoost]) ...")
    stack = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        n_jobs=-1,
        passthrough=False
    )

    # For stacking, we need to feed compatible inputs — use get_dummies if any estimator requires it
    if len(cat_cols) > 0:
        X_train_stack = pd.get_dummies(X_train, columns=cat_cols, drop_first=True)
        X_test_stack = pd.get_dummies(X_test, columns=cat_cols, drop_first=True)
        X_test_stack = X_test_stack.reindex(columns=X_train_stack.columns, fill_value=0)
    else:
        X_train_stack, X_test_stack = X_train.values, X_test.values

    stack.fit(X_train_stack, y_train)
    stack_res = evaluate_model("Stacking (XGB [+Cat])", stack, X_test_stack, y_test)
    results.append(stack_res)

    # Save comparison
    df_res = pd.DataFrame(results)
    df_res.to_csv(METRIC_CSV, index=False)
    print(f"\nSaved model comparison to {METRIC_CSV}")

    # Choose best model by AUC
    best = max(results, key=lambda r: r["auc"])
    best_name = best["model"]
    print(f"Best model by AUC: {best_name}")

    # save best model object
    if best_name.startswith("XGBoost"):
        joblib.dump(Xgb_model, BEST_MODEL_PATH)
    elif best_name == "CatBoost":
        joblib.dump(cb, BEST_MODEL_PATH)
    elif best_name.startswith("Stacking"):
        joblib.dump(stack, BEST_MODEL_PATH)
    else:
        joblib.dump(stack, BEST_MODEL_PATH)
    print(f"Saved best model to {BEST_MODEL_PATH}")

    # Optional Optuna tuning hook (informative)
    try:
        import optuna
        print("Optuna available. Running a short tuning loop for XGBoost (3 trials) — increase trials for real tuning.")
        def objective(trial):
            params = {
                "n_estimators": trial.suggest_categorical("n_estimators",[100,200,400]),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_loguniform("learning_rate", 1e-3, 1e-1),
                "subsample": trial.suggest_uniform("subsample", 0.6, 1.0)
            }
            model = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=RANDOM_STATE, **params)
            # quick CV
            X_cv = X_train_xgb if len(cat_cols)>0 else X_train.values
            scores = cross_val_score(model, X_cv, y_train, scoring="roc_auc", cv=3, n_jobs=-1)
            return np.mean(scores)

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=3, show_progress_bar=True)
        print("Optuna best params:", study.best_params)
        with open(os.path.join(ARTIFACT_DIR, "optuna_xgb_best.json"), "w") as f:
            json.dump(study.best_params, f, indent=2)
    except Exception:
        print("Optuna not installed or failed — skip automated tuning.")

if __name__ == "__main__":
    main()
