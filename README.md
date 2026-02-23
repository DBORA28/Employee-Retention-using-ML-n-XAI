# Employee-Retention-using-ML-n-XAI

## Overview
Employee-Retention-using-ML-n-XAI is a comprehensive machine learning project designed to predict employee attrition and analyze retention factors using Explainable Artificial Intelligence (XAI). The project combines data preprocessing, feature engineering, class imbalance handling, advanced ML models, and explainability techniques to help organizations understand why employees leave and improve retention strategies.

The system uses HR analytics data to:
- Predict employee attrition
- Identify important factors influencing retention
- Provide interpretable explanations using XAI methods
- Perform fairness analysis across demographic attributes

---

## Features
- **Employee Attrition Prediction:** Uses multiple machine learning models to classify whether an employee is likely to leave.
- **Feature Engineering Pipeline:** Generates meaningful features to improve model performance.
- **Class Imbalance Handling:** Applies SMOTE to balance attrition classes.
- **Explainable AI Integration:** Uses SHAP, LIME, PDP, and ELI5 for model interpretability.
- **Fairness Analysis:** Evaluates model bias across gender, age, and marital status.
- **End-to-End Pipeline:** Complete workflow from preprocessing to model training and explanation.

---

## Project Structure
```
Employee-Retention-using-ML-n-XAI/
├── data/                          # Dataset directory
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│
├── preprocess.py                  # Data cleaning & preprocessing
├── engineered_features.py         # Feature engineering logic
├── smote_generator.py             # SMOTE implementation
├── train_model.py                 # ML model training script
├── model_enhancements.py          # Model improvements & ensembles
├── explain.py                     # Explainable AI scripts
├── main.py                        # Main pipeline entry point
│
├── requirements.txt               # Python dependencies
└── README.md                      # Project documentation
```

---

## Setup Instructions

### 1. Prerequisites
Ensure you have Python 3.7+ installed. Install required dependencies:

```bash
pip install -r requirements.txt
```

---

### 2. Dataset Setup
The project uses the IBM HR Analytics Employee Attrition dataset.

- Ensure the file below exists inside the `data/` folder:

```
WA_Fn-UseC_-HR-Employee-Attrition.csv
```

---

### 3. Running the Project
Run the main pipeline from the project root:

```bash
python main.py
```

This will execute:
- Preprocessing
- Feature Engineering
- SMOTE Balancing
- Model Training
- Evaluation
- Explainability Analysis

---

## Usage
1. Prepare the dataset inside the data folder.
2. Run the pipeline using `main.py`.
3. The system will:
   - Train models
   - Evaluate performance metrics
   - Generate explainability insights
   - Analyze fairness metrics

---

## Dataset
The project uses the **IBM HR Analytics Employee Attrition Dataset**.

### Dataset Highlights:
- Employee demographics (Age, Gender, Marital Status)
- Job-related attributes (Role, Income, Experience)
- Work environment factors (Job Satisfaction, Work-Life Balance)
- Performance metrics

Target Variable:
```
Attrition (Yes / No)
```

---

## Requirements
```
numpy
pandas
scikit-learn
xgboost
catboost
imbalanced-learn
matplotlib
seaborn
shap
lime
eli5
```

Install using:

```bash
pip install -r requirements.txt
```

---

## Key Files
- **main.py:** Main execution file for the pipeline.
- **preprocess.py:** Data preprocessing and cleaning.
- **engineered_features.py:** Feature engineering logic.
- **train_model.py:** Training and evaluation of ML models.
- **explain.py:** Explainable AI analysis.
- **smote_generator.py:** Handles class imbalance using SMOTE.

---

## Models Used
- Logistic Regression
- Random Forest
- XGBoost
- CatBoost
- Stacking Ensemble Models

Evaluation Metrics:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

---

## Explainable AI Techniques
- **SHAP:** Feature importance visualization
- **LIME:** Local explanation of predictions
- **Partial Dependence Plots (PDP)**
- **ELI5:** Model interpretation

These techniques help answer:
> Why is an employee predicted to leave?

---

## Future Improvements
- Streamlit/Flask deployment
- Interactive dashboard visualization
- Hyperparameter tuning automation
- Real-time prediction interface
- Model monitoring system

---

## Acknowledgements
- IBM HR Analytics Dataset
- Open-source ML and Explainable AI libraries
- Scikit-learn and XAI community
