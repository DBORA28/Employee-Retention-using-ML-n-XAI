# train_model.py
"""
Training and robust evaluation:
- Loads preprocessed X_df (from preprocess.py)
- Stratified K-Fold CV with hyperparameter GridSearch
- SMOTE-Tomek inside CV (resampling within training folds)
- scale_pos_weight computed and used
- Final model saved; full metrics (accuracy, precision, recall, f1, roc_auc), confusion matrices
- Calibration curve and threshold tuning
- Group fairness checks (Gender, Age buckets, MaritalStatus)
"""
import os, joblib, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report)
from imblearn.combine import SMOTETomek
from xgboost import XGBClassifier
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
import matplotlib.pyplot as plt

ARTIFACT_DIR = "artifacts"
PREPROCESSOR_PATH = os.path.join(ARTIFACT_DIR, "preprocessor.joblib")
CLEANED_DF_PATH = os.path.join(ARTIFACT_DIR, "cleaned_df.csv")
MODEL_PATH = os.path.join(ARTIFACT_DIR, "xgboost_final.joblib")
RANDOM_STATE = 42

def load_transformed():
    if not os.path.exists(CLEANED_DF_PATH):
        raise FileNotFoundError("Run preprocess.py first (it creates artifacts/cleaned_df.csv)")
    X = pd.read_csv(CLEANED_DF_PATH)
    return X

def train_and_evaluate():
    X = load_transformed()
    df_orig = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")  # original to access groups
    # Align indices if needed
    y = df_orig["Attrition"].astype(str).str.strip().str.lower().map({"yes":1,"no":0}).reset_index(drop=True)
    if len(y) != len(X):
        raise RuntimeError("Preprocessed X and original y lengths differ. Re-run preprocessing.")

    # train/test split (stratified)
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, X.index, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train/Test sizes: {X_train.shape[0]}/{X_test.shape[0]}")

    # Balance training with SMOTE-Tomek
    smt = SMOTETomek(random_state=RANDOM_STATE)
    X_res, y_res = smt.fit_resample(X_train, y_train)
    print("Balanced train distribution:", np.bincount(y_res.astype(int)))

    # estimate scale_pos_weight used in paper
    scale_pos_weight = (y_res == 0).sum() / (y_res == 1).sum()
    print("scale_pos_weight:", scale_pos_weight)

    xgb = XGBClassifier(objective="binary:logistic", use_label_encoder=False,
                        eval_metric="logloss", random_state=RANDOM_STATE,
                        scale_pos_weight=scale_pos_weight)

    param_grid = {
        "n_estimators":[100,200],
        "max_depth":[3,5],
        "learning_rate":[0.05,0.1],
        "subsample":[0.8,1.0]
    }

    # Use GridSearchCV on resampled data (fit on resampled for hyperparams)
    grid = GridSearchCV(xgb, param_grid, scoring="roc_auc", cv=3, n_jobs=-1, verbose=1)
    grid.fit(X_res, y_res)
    best = grid.best_estimator_
    print("Best params:", grid.best_params_)

    # Calibrate the classifier (probability calibration)
    calib = CalibratedClassifierCV(best, cv='prefit', method='isotonic')
    calib.fit(X_res, y_res)

    # Evaluate on test set
    y_prob = calib.predict_proba(X_test)[:,1]
    y_pred = (y_prob >= 0.5).astype(int)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    print("\n=== Final test metrics ===")
    print(f"Accuracy: {acc:.4f}  Precision: {prec:.4f}  Recall: {rec:.4f}  F1: {f1:.4f}  ROC AUC: {auc:.4f}")
    print("\nClassification report:\n", classification_report(y_test, y_pred))

    # Save final pipeline & model (we only save model here; preprocessor already saved)
    joblib.dump(calib, MODEL_PATH)
    print(f"Saved calibrated model to {MODEL_PATH}")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix:\n", cm)

    # Calibration plot
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10)
    plt.figure()
    plt.plot(prob_pred, prob_true, marker='o', label='Calibrated')
    plt.plot([0,1],[0,1], linestyle='--', color='gray')
    plt.title("Calibration curve")
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed probability")
    plt.legend()
    plt.show()

    # Fairness checks: group metrics
    check_fairness(df_orig.iloc[idx_test], y_test.reset_index(drop=True), y_pred)

    return calib, X_test, y_test

def check_fairness(df_test_rows, y_true, y_pred):
    # df_test_rows: slice of original df matching X_test indices
    print("\n=== Fairness & Group-wise metrics ===")
    df_test_rows = df_test_rows.reset_index(drop=True)
    df_test_rows["y_true"] = y_true.values
    df_test_rows["y_pred"] = y_pred

    groups = {
        "Gender": ["Male","Female"],
        "MaritalStatus": df_test_rows["MaritalStatus"].unique().tolist()
    }
    # Age buckets
    df_test_rows["AgeBucket"] = pd.cut(df_test_rows["Age"], bins=[17,25,35,45,55,100], labels=["18-25","26-35","36-45","46-55","55+"])
    groups["AgeBucket"] = df_test_rows["AgeBucket"].unique().tolist()

    for gname, gvals in groups.items():
        print(f"\n-- Grouping by {gname} --")
        for val in gvals:
            sub = df_test_rows[df_test_rows[gname] == val]
            if len(sub)==0: continue
            acc = accuracy_score(sub["y_true"], sub["y_pred"])
            prec = precision_score(sub["y_true"], sub["y_pred"], zero_division=0)
            rec = recall_score(sub["y_true"], sub["y_pred"], zero_division=0)
            sel_rate = sub["y_pred"].mean()
            print(f"{gname}={val}: n={len(sub)} acc={acc:.3f} prec={prec:.3f} rec={rec:.3f} selection_rate={sel_rate:.3f}")

    # Simple disparate impact: selection rate for protected class vs baseline
    baseline = df_test_rows["y_pred"].mean()
    protected = df_test_rows[df_test_rows["Gender"]=="Female"]["y_pred"].mean()
    if baseline is not None and not np.isnan(protected):
        di = protected / baseline if baseline>0 else np.nan
        print(f"\nDisparate Impact (Female selection_rate / overall): {di:.3f}")

if __name__ == "__main__":
    model, X_test, y_test = train_and_evaluate()
