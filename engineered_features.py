# engineered_features.py
"""
Engineered features builder for IBM HR Attrition dataset.

- Loads WA_Fn-UseC_-HR-Employee-Attrition.csv
- Validates required columns (fail-fast if critical columns missing)
- Creates derived features described in the plan:
    - TenureVelocity
    - GrowthStagnationYears
    - SalaryToAgeRatio
    - OvertimeIntensity
    - SalaryPercentileInDept
    - DeptAttritionRate
    - JobChangeRate
    - RecentHireFlag
    - EngagementProxy (if component features exist)
    - SalaryNormalized (MonthlyIncome / MonthlyRate) (useful when both exist)
- Saves augmented CSV to artifacts/engineered_hr.csv
- Exports JSON manifest listing new features and formulas
"""
import os
import json
import pandas as pd
import numpy as np
from typing import List

DATA_CSV = "WA_Fn-UseC_-HR-Employee-Attrition.csv"
ARTIFACT_DIR = "artifacts"
OUT_CSV = os.path.join(ARTIFACT_DIR, "engineered_hr.csv")
MANIFEST = os.path.join(ARTIFACT_DIR, "engineered_manifest.json")
RNG = 42

# Required baseline features from the paper (we'll check these exist)
REQUIRED = [
    "Age","MonthlyIncome","Attrition","MonthlyRate","BusinessTravel","NumCompaniesWorked",
    "DailyRate","Department","OverTime","DistanceFromHome","PercentSalaryHike",
    "Education","PerformanceRating","EducationField","RelationshipSatisfaction",
    "StockOptionLevel","TotalWorkingYears","Gender","TrainingTimesLastYear",
    "HourlyRate","WorkLifeBalance","JobInvolvement","YearsAtCompany","JobLevel",
    "YearsInCurrentRole","JobRole","YearsSinceLastPromotion","JobSatisfaction",
    "YearsWithCurrentManager","MaritalStatus"
]

def fail_if_missing(df, keys: List[str]):
    missing = [k for k in keys if k not in df.columns]
    if missing:
        raise RuntimeError(f"Dataset is missing critical columns required for engineering: {missing}")

def percentile_in_group(series, group):
    """Return percentile rank of series within group (0-1), index-aligned."""
    # group must be a series or array-like with same index as series
    return series.groupby(group).transform(lambda s: s.rank(pct=True))

def build_features(df: pd.DataFrame) -> (pd.DataFrame, dict):
    df = df.copy()
    manifest = {}

    # Ensure target mapping
    if df["Attrition"].dtype != int and df["Attrition"].dtype != float:
        df["Attrition"] = df["Attrition"].astype(str).str.strip().str.lower().map({"yes":1,"no":0})
    if df["Attrition"].isnull().any():
        raise RuntimeError("Attrition column contains unexpected values after mapping to 0/1.")

    # 1) TenureVelocity = YearsAtCompany / Age
    if ("YearsAtCompany" in df.columns) and ("Age" in df.columns):
        df["TenureVelocity"] = df["YearsAtCompany"] / (df["Age"].replace(0, np.nan))
        df["TenureVelocity"].fillna(0, inplace=True)
        manifest["TenureVelocity"] = "YearsAtCompany / Age"
    else:
        raise RuntimeError("YearsAtCompany and Age required for TenureVelocity")
owthStagnati
    # 2) GronYears = YearsAtCompany - YearsSinceLastPromotion
    if ("YearsAtCompany" in df.columns) and ("YearsSinceLastPromotion" in df.columns):
        df["GrowthStagnationYears"] = df["YearsAtCompany"] - df["YearsSinceLastPromotion"]
        manifest["GrowthStagnationYears"] = "YearsAtCompany - YearsSinceLastPromotion"
    else:
        raise RuntimeError("YearsAtCompany and YearsSinceLastPromotion required")

    # 3) SalaryToAgeRatio = MonthlyIncome / Age
    if "MonthlyIncome" in df.columns and "Age" in df.columns:
        df["SalaryToAgeRatio"] = df["MonthlyIncome"] / (df["Age"].replace(0, np.nan))
        df["SalaryToAgeRatio"].fillna(df["MonthlyIncome"].median(), inplace=True)
        manifest["SalaryToAgeRatio"] = "MonthlyIncome / Age"
    
    # 3) SalaryToAgeRatio = MonthlyIncome / Age
    if "MonthlyIncome" in df.columns and "Age" in df.columns:
        df["SalaryToAgeRatio"] = df["MonthlyIncome"] / (df["Age"].replace(0, np.nan))
        df["SalaryToAgeRatio"].replace([np.inf, -np.inf], np.nan, inplace=True)
        manifest["SalaryToAgeRatio"] = "MonthlyIncome / Age"


    # 4) OvertimeIntensity = OverTime (Yes=1) * YearsWithCurrentManager
    if "OverTime" in df.columns:
        df["OvertimeFlag"] = df["OverTime"].astype(str).str.strip().str.lower().map({"yes":1,"no":0}).fillna(0)
        if "YearsWithCurrentManager" in df.columns:
            df["OvertimeIntensity"] = df["OvertimeFlag"] * df["YearsWithCurrentManager"]
            manifest["OvertimeIntensity"] = "OverTimeFlag * YearsWithCurrentManager"
        else:
            df["OvertimeIntensity"] = df["OvertimeFlag"]
            manifest["OvertimeIntensity"] = "OverTimeFlag (YearsWithCurrentManager missing)"
    else:
        raise RuntimeError("OverTime required for OvertimeIntensity")
    
    if "YearsSinceLastPromotion" in df.columns and "YearsAtCompany" in df.columns:
        df["CareerStagnationFlag"] = (
            df["YearsSinceLastPromotion"] > (df["YearsAtCompany"] / 2)
        ).astype(int)
    else:
        df["CareerStagnationFlag"] = 0
    manifest["CareerStagnationFlag"] = (
        "1 if YearsSinceLastPromotion > (YearsAtCompany/2) else 0"
    )

    # 5) SalaryPercentileInDept = percentile rank of MonthlyIncome within Department
    if ("MonthlyIncome" in df.columns) and ("Department" in df.columns):
        df["SalaryPercentileInDept"] = percentile_in_group(df["MonthlyIncome"], df["Department"])
        manifest["SalaryPercentileInDept"] = "Percentile rank of MonthlyIncome within Department"
    else:
        # department missing isn't fatal but warn and set NaN
        df["SalaryPercentileInDept"] = np.nan
        manifest["SalaryPercentileInDept"] = "NOT_COMPUTED (MonthlyIncome or Department missing)"

    # 6) DeptAttritionRate = historical attrition rate per department (computed from dataset)
    if "Department" in df.columns:
        dept_rate = df.groupby("Department")["Attrition"].mean()
        df["DeptAttritionRate"] = df["Department"].map(dept_rate.to_dict())
        manifest["DeptAttritionRate"] = "Dept-level Attrition rate computed from dataset"
    else:
        df["DeptAttritionRate"] = np.nan
        manifest["DeptAttritionRate"] = "NOT_COMPUTED (Department missing)"

    # 7) JobChangeRate = NumCompaniesWorked / TotalWorkingYears (guard)
    if ("NumCompaniesWorked" in df.columns) and ("TotalWorkingYears" in df.columns):
        df["JobChangeRate"] = df["NumCompaniesWorked"] / df["TotalWorkingYears"].replace(0, np.nan)
        df["JobChangeRate"].fillna(df["NumCompaniesWorked"], inplace=True)
        manifest["JobChangeRate"] = "NumCompaniesWorked / TotalWorkingYears"
    else:
        df["JobChangeRate"] = np.nan
        manifest["JobChangeRate"] = "NOT_COMPUTED (NumCompaniesWorked or TotalWorkingYears missing)"

    # 8) RecentHireFlag = 1 if YearsAtCompany <= 2 else 0
    df["RecentHireFlag"] = (df["YearsAtCompany"] <= 2).astype(int)
    manifest["RecentHireFlag"] = "YearsAtCompany <= 2"

    # 9) SalaryNormalized = MonthlyIncome / MonthlyRate (if MonthlyRate exists)
    if ("MonthlyIncome" in df.columns) and ("MonthlyRate" in df.columns):
        # monthly rate in dataset is a different measure; but create ratio
        df["SalaryNormalized"] = df["MonthlyIncome"] / (df["MonthlyRate"].replace(0, np.nan))
        df["SalaryNormalized"].replace([np.inf, -np.inf], np.nan, inplace=True)
        df["SalaryNormalized"].fillna(df["MonthlyIncome"] / (df["MonthlyIncome"].median() + 1), inplace=True)
        manifest["SalaryNormalized"] = "MonthlyIncome / MonthlyRate"
    else:
        df["SalaryNormalized"] = np.nan
        manifest["SalaryNormalized"] = "NOT_COMPUTED"

    # 10) EngagementProxy = average of JobSatisfaction, WorkLifeBalance, EnvironmentSatisfaction (if exist)
    engagement_components = [c for c in ["JobSatisfaction", "WorkLifeBalance", "EnvironmentSatisfaction",
                                         "RelationshipSatisfaction", "JobInvolvement"] if c in df.columns]
    if engagement_components:
        df["EngagementProxy"] = df[engagement_components].mean(axis=1)
        manifest["EngagementProxy"] = f"mean({','.join(engagement_components)})"
    else:
        df["EngagementProxy"] = np.nan
        manifest["EngagementProxy"] = "NOT_COMPUTED (no engagement components found)"

    # 11) PeerAttritionRate (dept-level used as peer proxy)
    df["PeerAttritionRate"] = df["DeptAttritionRate"]
    manifest["PeerAttritionRate"] = "Alias of DeptAttritionRate (proxy for peers)"

    # 12) CareerStagnationFlag = 1 if YearsSinceLastPromotion > YearsAtCompany/2 (arbitrary signal)
    df["CareerStagnationFlag"] = ((df["YearsSinceLastPromotion"] > (df["YearsAtCompany"] / 2)).astype(int)
                                 if ("YearsSinceLastPromotion" in df.columns) else 0)
    manifest["CareerStagnationFlag"] = "YearsSinceLastPromotion > YearsAtCompany/2"

    # Clip / fill any infinities/nans conservatively
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    return df, manifest

def main():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    print("Loading dataset:", DATA_CSV)
    if not os.path.exists(DATA_CSV):
        raise FileNotFoundError(f"Dataset file not found: {DATA_CSV}")
    df = pd.read_csv(DATA_CSV)

    # Validate baseline presence (fail-fast on critical subset)
    critical = ["Age","YearsAtCompany","MonthlyIncome","OverTime","YearsSinceLastPromotion"]
    fail_if_missing(df, critical)

    df_eng, manifest = build_features(df)

    # Save
    df_eng.to_csv(OUT_CSV, index=False)
    with open(MANIFEST, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Engineered data saved to: {OUT_CSV}")
    print(f"Manifest saved to: {MANIFEST}")
    print("New features created:", list(manifest.keys()))

if __name__ == "__main__":
    main()
