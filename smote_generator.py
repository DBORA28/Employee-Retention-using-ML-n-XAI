# smote_generator.py
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTENC

INPUT_CSV = "WA_Fn-UseC_-HR-Employee-Attrition.csv"
TARGET = "Attrition"

# Columns you consider categorical (will filter to what's present)
DECLARED_CAT_COLS = [
    "BusinessTravel","Department","EducationField","Gender",
    "JobRole","MaritalStatus","Over18","OverTime"
]

def main():
    df = pd.read_csv(INPUT_CSV)
    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' not found in {INPUT_CSV}")

    # Separate
    y = df[TARGET].map({"No": 0, "Yes": 1})
    X = df.drop(columns=[TARGET])

    # Split FIRST (no leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Work only on training set
    X_train_enc = X_train.copy()

    # Identify categorical columns safely (present + object/category dtypes)
    present_cats = [c for c in DECLARED_CAT_COLS if c in X_train_enc.columns]
    inferred_obj = [c for c in X_train_enc.columns if X_train_enc[c].dtype == "object"]
    cat_cols = list(dict.fromkeys(present_cats + inferred_obj))  # unique, preserve order

    # Save mapping of codes -> categories to restore later
    cat_categories = {}
    for c in cat_cols:
        X_train_enc[c] = X_train_enc[c].astype("category")
        cat_categories[c] = X_train_enc[c].cat.categories
        X_train_enc[c] = X_train_enc[c].cat.codes  # encode IN-PLACE (no extra columns)

    # Categorical indices must be positions in X_train_enc RIGHT NOW
    cat_idx = [X_train_enc.columns.get_loc(c) for c in cat_cols]

    # SMOTE-NC on the full encoded training frame (no column reordering!)
    smote_nc = SMOTENC(
        categorical_features=cat_idx,
        sampling_strategy=1.0,
        random_state=42
    )
    X_res, y_res = smote_nc.fit_resample(X_train_enc, y_train)

    # Restore categorical labels from codes
    X_res_final = X_res.copy()
    for c in cat_cols:
        cats = cat_categories[c]
        X_res_final[c] = X_res_final[c].map(dict(enumerate(cats)))

    # Add target back as strings
    X_res_final[TARGET] = pd.Series(y_res).map({0: "No", 1: "Yes"})

    # Overwrite hr.csv with the oversampled TRAINING SET (by your request)
    X_res_final.to_csv(INPUT_CSV, index=False)

    # Helpful prints
    print("SMOTE done.")
    print("Train (original) class counts:\n", y_train.value_counts())
    print("Train (resampled) class counts:\n", pd.Series(y_res).value_counts())
    print(f"Saved oversampled training set back to {INPUT_CSV} (test set kept separate).")

if __name__ == "__main__":
    main()
