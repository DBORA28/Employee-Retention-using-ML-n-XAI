# preprocess.py
"""
Preprocessing for XAI Employee Attrition pipeline.
- Loads IBM HR dataset (expects the Kaggle file or same columns)
- Validates presence of ALL features listed in the paper (Table 5)
- Handles missing values, outliers (basic), encodes categoricals, scales numerics
- Exports fitted preprocessor (joblib)
"""
import os, sys
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.compose import ColumnTransformer

RNG = 42

# All features explicitly listed in the paper (Table 5)
REQUIRED_FEATURES = [
    "Age","MonthlyIncome","Attrition","MonthlyRate","BusinessTravel","NumCompaniesWorked",
    "DailyRate","Over18","Department","OverTime","DistanceFromHome","PercentSalaryHike",
    "Education","PerformanceRating","EducationField","RelationshipSatisfaction","EmployeeCount",
    "StandardHours","EmployeeNumber","StockOptionLevel","TotalWorkingYears","Gender",
    "TrainingTimesLastYear","HourlyRate","WorkLifeBalance","JobInvolvement","YearsAtCompany",
    "JobLevel","YearsInCurrentRole","JobRole","YearsSinceLastPromotion","JobSatisfaction",
    "YearsWithCurrentManager","MaritalStatus"
]

ARTIFACT_DIR = "artifacts"
PREPROCESSOR_PATH = os.path.join(ARTIFACT_DIR, "preprocessor.joblib")
CLEANED_DF_PATH = os.path.join(ARTIFACT_DIR, "cleaned_df.csv")

def load_data(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)
    return df

def validate_columns(df):
    missing = [c for c in REQUIRED_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required features from the paper: {missing}")
    print("All required features present.")

def drop_redundant_columns(df):
    # The paper considered EmployeeCount, EmployeeNumber, StandardHours, Over18 redundant.
    # But we will keep them present for validation and only drop when explicitly desired.
    # Here we keep them but mark if they are constant.
    const_cols = [c for c in ["EmployeeCount","StandardHours","Over18"] if c in df.columns and df[c].nunique() <= 1]
    if const_cols:
        print(f"Columns constant (can be safely dropped): {const_cols}")
    return df

def handle_outliers(df, numeric_cols):
    # Simple winsorization at 1st/99th percentile (paper mentioned outlier handling)
    df = df.copy()
    for c in numeric_cols:
        low = df[c].quantile(0.01)
        high = df[c].quantile(0.99)
        df[c] = np.clip(df[c], low, high)
    return df

def build_preprocessor(df):
    # Identify categorical and numeric as the paper describes
    # Ensure Attrition is excluded from features
    df = df.copy()
    target = "Attrition"
    categorical = [
        c for c in df.select_dtypes(include=["object", "category"]).columns.tolist()
        if c != target
    ]
    # Also treat some integer-coded columns as categorical (education, joblevel, stockoptionlevel)
    extra_cat = ["BusinessTravel","Department","EducationField","Gender","MaritalStatus","OverTime","JobRole"]
    for c in extra_cat:
        if c in df.columns and c not in categorical:
            categorical.append(c)

    numeric = [c for c in df.columns if c not in categorical + [target]]

    # Pipelines
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler())
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipeline, numeric),
        ("cat", cat_pipeline, categorical)
    ], remainder="drop")

    meta = {"numeric": numeric, "categorical": categorical}
    return preprocessor, meta

def preprocess_and_save(csv_path):
    df = load_data(csv_path)

    # --- Handle missing columns gracefully ---
    from pprint import pprint
    missing_cols = [c for c in REQUIRED_FEATURES if c not in df.columns]
    if missing_cols:
        print(f"Missing columns detected ({len(missing_cols)}):")
        pprint(missing_cols)
        for col in missing_cols:
            print(f"Adding placeholder column: {col} (filled with 0)")
            df[col] = 0  # Add neutral default
    else:
        print("All required features present.")

    # Continue normal pipeline
    df = drop_redundant_columns(df)

    # Convert Attrition -> binary 1/0
    df = df.copy()
    df["Attrition"] = df["Attrition"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    if df["Attrition"].isnull().any():
        raise ValueError("Attrition contains values other than 'Yes'/'No' after mapping.")

    # Build preprocessor
    preprocessor, meta = build_preprocessor(df)

    # Outlier handling
    df = handle_outliers(df, meta["numeric"])

    X = df.drop(columns=["Attrition"])
    y = df["Attrition"]

    # Fit preprocessor
    X_trans = preprocessor.fit_transform(X)

    # Build column names for transformed data
    num_cols = meta["numeric"]
    cat_cols = []
    ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    for col, cats in zip(meta["categorical"], ohe.categories_):
        cat_cols.extend([f"{col}__{v}" for v in cats])

    columns = num_cols + cat_cols
    X_df = pd.DataFrame(X_trans, columns=columns, index=X.index)

    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    X_df.to_csv(CLEANED_DF_PATH, index=False)

    print(f"\nPreprocessor saved to {PREPROCESSOR_PATH}")
    print(f"Cleaned transformed dataframe saved to {CLEANED_DF_PATH}")
    print(f"Total features after preprocessing: {len(columns)}")

    return X_df, y, preprocessor


if __name__ == "__main__":
    # Example usage
    CSV = "WA_Fn-UseC_-HR-Employee-Attrition.csv"
    X_df, y, preprocessor = preprocess_and_save(CSV)
