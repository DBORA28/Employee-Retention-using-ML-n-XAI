# explain.py
"""
Explainability and interpretability:
- Loads calibrated model and preprocessor
- Produces SHAP global and local plots (TreeExplainer)
- Produces LIME local explanations
- Partial Dependence Plots (PDP) for top features
- ELI5 permutation importance
- Saves figures under artifacts/plots
Note: this script is verbose and interactive output (plots) is expected.
"""
import os, joblib
import numpy as np
import pandas as pd
import shap
import lime.lime_tabular
import matplotlib.pyplot as plt
from sklearn.inspection import PartialDependenceDisplay
from eli5.sklearn import PermutationImportance
import eli5

ARTIFACT_DIR = "artifacts"
MODEL_PATH = os.path.join(ARTIFACT_DIR, "xgboost_final.joblib")
PREPROCESSOR_PATH = os.path.join(ARTIFACT_DIR, "preprocessor.joblib")
CLEANED_DF_PATH = os.path.join(ARTIFACT_DIR, "cleaned_df.csv")
PLOTS_DIR = os.path.join(ARTIFACT_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

def load_all():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Run train_model.py first to produce the model.")
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    X = pd.read_csv(CLEANED_DF_PATH)
    return model, preprocessor, X

def shap_analysis(model, X, max_display=20):
    print("Running SHAP (TreeExplainer) ...")

    import shap
    from xgboost import XGBClassifier
    import numpy as np
    import types

    # Unwrap model if it's CalibratedClassifierCV
    base = getattr(model, "base_estimator", None) or getattr(model, "estimator", None) or model

    # Fix for XGBoost 2.x: sanitize base_score
    if isinstance(base, XGBClassifier):
        try:
            booster = base.get_booster()
            learner_params = booster.attr("learner_model_param")
            if learner_params and "[5E-1]" in learner_params:
                print("[INFO] Fixing XGBoost base_score format bug for SHAP...")
                booster.set_attr(learner_model_param=learner_params.replace("[5E-1]", "0.5"))
        except Exception:
            pass

    # Sample a subset for performance
    sample = X.sample(n=min(2000, len(X)), random_state=42)

    try:
        explainer = shap.TreeExplainer(base)
        shap_values = explainer.shap_values(sample)

        shap.summary_plot(shap_values, sample, plot_type="bar", max_display=max_display, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "shap_summary_bar.png"))
        plt.close()

        shap.summary_plot(shap_values, sample, max_display=max_display, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "shap_summary_beeswarm.png"))
        plt.close()

        print("Saved SHAP summary plots using TreeExplainer.")

    except Exception as e:
        print(f"[WARNING] TreeExplainer failed ({e}). Switching to KernelExplainer fallback...")

        # Build a safe wrapper for predict_proba to avoid feature_names_in_ mutation
        def safe_predict_proba(X_batch):
            X_batch = np.array(X_batch)
            return base.predict_proba(X_batch)

        background = shap.sample(X, 100, random_state=42)
        explainer = shap.KernelExplainer(safe_predict_proba, background)
        shap_values = explainer.shap_values(sample, nsamples=100)

        shap.summary_plot(shap_values, sample, plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOTS_DIR, "shap_kernel_bar.png"))
        plt.close()

        print("Saved SHAP summary plots using KernelExplainer fallback.")



def lime_analysis(model, X):
    print("Running LIME explanations ...")
    sample = X.sample(n=min(500, len(X)), random_state=42)
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=np.array(sample),
        feature_names=sample.columns.tolist(),
        mode="classification"
    )
    i = np.random.randint(0, sample.shape[0])
    exp = explainer.explain_instance(sample.iloc[i].values, model.predict_proba, num_features=10)
    with open(os.path.join(PLOTS_DIR, "lime_explanation.txt"), "w") as f:
        f.write(str(exp.as_list()))
    print(f"Saved LIME explanation for instance index {i} to text file.")

def pdp_plots(model, X, features):
    print("Generating PDPs for top features:", features)
    # ensure model can accept DataFrame
    for feat in features:
        try:
            PartialDependenceDisplay.from_estimator(model, X, [feat])
            plt.tight_layout()
            plt.savefig(os.path.join(PLOTS_DIR, f"pdp_{feat}.png"))
            plt.close()
        except Exception as e:
            print(f"Could not create PDP for {feat}: {e}")

def eli5_permutation(model, X, y):
    print("Running ELI5 permutation importance ...")
    # Using sample to speed-up
    sample = X.sample(n=min(1000, len(X)), random_state=42)
    # For y, read original dataset mapping
    df_orig = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")
    y_full = df_orig["Attrition"].astype(str).str.strip().str.lower().map({"yes":1,"no":0})
    y_sample = y_full.loc[sample.index]
    perm = PermutationImportance(model, random_state=42).fit(sample, y_sample)
    html = eli5.format_as_text(eli5.explain_weights(perm, feature_names=sample.columns.tolist()))
    with open(os.path.join(PLOTS_DIR, "eli5_permutation.txt"), "w") as f:
        f.write(html)
    print("Saved ELI5 permutation importance (text).")
from sklearn.metrics import (
    roc_curve, roc_auc_score, precision_recall_curve, average_precision_score,
    confusion_matrix, brier_score_loss
)
from sklearn.calibration import calibration_curve

def plot_roc(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={auc:.3f}")
    plt.plot([0,1],[0,1],"--", color="gray")
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.savefig(os.path.join(PLOTS_DIR, "roc_curve.png"))
    plt.close()

def plot_pr(y_true, y_prob):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    plt.figure()
    plt.plot(recall, precision, label=f"AP={ap:.3f}")
    plt.title("Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.grid(True, alpha=0.2)
    plt.legend()
    plt.savefig(os.path.join(PLOTS_DIR, "precision_recall.png"))
    plt.close()

def plot_calibration(y_true, y_prob, n_bins=10):
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
    brier = brier_score_loss(y_true, y_prob)
    plt.figure()
    plt.plot(mean_pred, frac_pos, "o-", label=f"Brier={brier:.3f}")
    plt.plot([0,1],[0,1],"--", color="gray")
    plt.title("Calibration Curve")
    plt.xlabel("Predicted Probability")
    plt.ylabel("Observed Probability")
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.savefig(os.path.join(PLOTS_DIR, "calibration_curve.png"))
    plt.close()

def plot_confusion(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure()
    plt.imshow(cm, cmap="Blues")
    plt.title(f"Confusion Matrix @ threshold={threshold}")
    plt.colorbar()
    plt.savefig(os.path.join(PLOTS_DIR, "confusion_matrix.png"))
    plt.close()

def plot_ks(y_true, y_prob):
    sorted_idx = np.argsort(y_prob)
    y_sorted = np.array(y_true)[sorted_idx]
    cdf_pos = np.cumsum(y_sorted) / np.sum(y_sorted)
    cdf_neg = np.cumsum(1 - y_sorted) / np.sum(1 - y_sorted)
    ks = np.max(np.abs(cdf_pos - cdf_neg))

    plt.figure()
    plt.plot(cdf_pos, label="Positive CDF")
    plt.plot(cdf_neg, label="Negative CDF")
    plt.title(f"KS Curve (KS={ks:.3f})")
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.savefig(os.path.join(PLOTS_DIR, "ks_curve.png"))
    plt.close()

def plot_lift_gain(y_true, y_prob, bins=10):
    df = pd.DataFrame({"y": y_true, "p": y_prob}).sort_values("p", ascending=False)
    df["decile"] = pd.qcut(df["p"], bins, duplicates="drop")

    lift_table = df.groupby("decile")["y"].agg(["count","sum"])
    lift_table["rate"] = lift_table["sum"] / lift_table["count"]

    plt.figure()
    plt.plot(lift_table["rate"].values)
    plt.title("Lift Chart")
    plt.xlabel("Decile")
    plt.ylabel("Lift")
    plt.grid(True, alpha=0.2)
    plt.savefig(os.path.join(PLOTS_DIR, "lift_chart.png"))
    plt.close()
if __name__ == "__main__":
    model, preprocessor, X = load_all()
    
    # Generate y_true properly
    df_orig = pd.read_csv("WA_Fn-UseC_-HR-Employee-Attrition.csv")
    y_true = df_orig["Attrition"].str.lower().map({"yes":1,"no":0}).values

    # Get predicted probabilities
    y_prob = model.predict_proba(X)[:,1]

    # --- NEW EVALUATION PLOTS ---
    plot_roc(y_true, y_prob)
    plot_pr(y_true, y_prob)
    plot_calibration(y_true, y_prob)
    plot_confusion(y_true, y_prob)
    plot_ks(y_true, y_prob)
    plot_lift_gain(y_true, y_prob)

    # --- EXISTING EXPLAINABILITY ---
    shap_analysis(model, X)

    top_feats = X.columns[:6].tolist()
    pdp_plots(model, X.sample(n=min(1000, len(X)), random_state=42), top_feats)

    lime_analysis(model, X)
    eli5_permutation(model, X, None)

    print(" All explainability + evaluation plots saved in artifacts/plots/")


