# Predicting Elevated Glycemic Risk

A machine learning project that evaluates whether demographic, lifestyle, and non-glycemic clinical variables can predict elevated glycemic risk in new patient records.

## Project Overview

This project builds and compares several binary classification models to predict **elevated glycemic risk**. The analysis is framed around a healthcare risk-screening use case: if a reliable model can identify higher-risk patients early, clinics or care managers could prioritize monitoring, follow-up, and preventive interventions more efficiently.

The notebook includes:
- data cleaning and target construction
- exploratory data analysis (EDA)
- preprocessing with pipelines
- baseline model training
- hyperparameter tuning
- model comparison and discussion

## Research Goals

### Primary Goal
Build and compare binary classification models that predict elevated glycemic risk in new patient records, and identify the model that generalizes best to unseen data.

### Secondary Goal - Interpretation
Extract interpretable insights about which demographic, lifestyle, and clinical factors are most associated with elevated glycemic risk.

### Secondary Goal - Descriptive Analytics
Conduct descriptive analyses of the selected predictors and examine how patient characteristics differ across elevated-risk and non-elevated-risk groups.

## Dataset

- **Source:** Kaggle diabetes prediction dataset
- **Rows:** 10,000 patient records
- **Original columns:** 21
- **Modeling dataset:** 18 columns after cleaning and target construction

### Target Variable
A binary target variable, `elevated_glycemic_risk`, was created as:
- `1` if **fasting blood glucose >= 100** or **HbA1c >= 6.5**
- `0` otherwise

Because fasting blood glucose and HbA1c were used to define the target, both variables were removed from the predictors to avoid target leakage.

## Data Cleaning Summary

The notebook performs the following cleaning steps:
- removes `Unnamed: 0` as a non-informative index column
- removes `cholesterol_total` to reduce redundancy with HDL and LDL
- standardizes column names to lowercase with underscores
- fills missing values in `alcohol_consumption` with `"Unknown"`
- removes duplicate rows
- constructs the binary target variable
- excludes leakage variables from the feature set

## Exploratory Data Analysis

The EDA section examines:
- target class distribution
- numeric predictor distributions
- boxplots of predictors by glycemic risk group
- grouped mean comparisons
- correlation heatmap of numeric predictors

### Key EDA Finding
The target variable is **severely imbalanced**. Approximately **94.77%** of patients are labeled as elevated risk. This imbalance strongly influences model behavior and is central to interpreting the results.

## Preprocessing

Before modeling, the data are split into training and test sets using a **stratified 80/20 split**. Preprocessing is handled with a scikit-learn pipeline:
- numeric features: median imputation + standard scaling
- categorical features: most-frequent imputation + one-hot encoding

This ensures that all transformations are applied consistently during training and evaluation.

## Models Trained

### Baseline Models
- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

### Tuned Models
The same three models were tuned using **GridSearchCV** with **5-fold StratifiedKFold cross-validation**.

## Evaluation Metrics

Because the target is highly imbalanced, the notebook does not rely on accuracy alone. The following metrics are reported:
- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

## Main Results

### Baseline Results
- **Logistic Regression:** Accuracy = 0.5375, Balanced Accuracy = 0.4906, ROC-AUC = 0.4893
- **Random Forest:** Accuracy = 0.9475, Balanced Accuracy = 0.5000, ROC-AUC = 0.5350
- **Gradient Boosting:** Accuracy = 0.9470, Balanced Accuracy = 0.4997, ROC-AUC = 0.5055

### Tuned Results
- **Tuned Logistic Regression:** Accuracy = 0.5015, Balanced Accuracy = 0.4716, ROC-AUC = 0.4869
- **Tuned Random Forest:** Accuracy = 0.9475, Balanced Accuracy = 0.5000
- **Tuned Gradient Boosting:** Accuracy = 0.9460, Balanced Accuracy = 0.4992

## Final Conclusion

Although several models achieved very high overall accuracy, the project concludes that **none of the trained models are suitable for real-world deployment** in the current problem setup.

The main reason is that the target variable is extremely imbalanced. The tree-based models achieved high accuracy largely by predicting the majority class, not by meaningfully distinguishing elevated-risk from non-elevated-risk patients. Metrics such as balanced accuracy and ROC-AUC show that model discrimination remained weak.

This project demonstrates an important applied machine learning lesson: **high accuracy can be misleading in imbalanced classification problems**.

## Future Work

Suggested next steps include:
1. redefine the target variable so that it is more clinically informative and less imbalanced
2. test imbalance-specific methods such as resampling or threshold tuning
3. add richer predictors such as longitudinal measurements, medication history, or comorbidities
4. consider predicting a continuous glycemic measure instead of a heavily imbalanced binary label
5. continue prioritizing balanced accuracy, ROC-AUC, precision, and recall over raw accuracy

## Repository / File Structure

```text
.
├── Analysis_Report.html      # The html report
├── Analysis_Report.ipynb     # Main notebook with full workflow and write-up
├── diabetes_dataset.csv      # Input dataset
└── README.md                 # Project overview and usage notes
```

## How to Run

1. Place `Anlysis_Report.ipynb` and `diabetes_dataset.csv` in the same working directory.
2. Open the notebook in Jupyter Notebook, JupyterLab, or VS Code.
3. Run all cells in order from top to bottom.
4. Review the tables, figures, and final discussion for conclusions.

## Python Libraries Used

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
