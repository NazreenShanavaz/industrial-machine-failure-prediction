# Industrial Machine Failure Prediction

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat-square&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Classification-EC6B23?style=flat-square)
![SMOTE](https://img.shields.io/badge/Imbalanced--learn-Sampling-9B59B6?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-Predictive%20Maintenance-2E8B57?style=flat-square)

## Overview

An end-to-end machine learning project that predicts potential industrial machine failures using operational sensor measurements.

The project explores exploratory data analysis, feature selection, multiple classification algorithms, class imbalance handling, cross-validation, hyperparameter tuning, and model deployment through an interactive Streamlit application.

The objective is to identify potential machine failure conditions and support data-driven predictive maintenance decisions.
## Live Demo

**Try the deployed application:** [Industrial Machine Failure Prediction](https://ai4i-industrialmachine-failure-prediction.streamlit.app/)

Explore the interactive application by entering machine operating measurements and generating failure predictions.

**Built with:** Python | XGBoost | Scikit-learn | Streamlit

## Dataset

**AI4I 2020 Predictive Maintenance Dataset – UCI Machine Learning Repository**

- 10,000 records
- 14 original features
- Binary classification
- Target: `Machine failure` (0 = No Failure, 1 = Failure)
- Failure class: approximately 3.39% of the dataset

### Selected Features

| Feature | Description |
|---|---|
| Air temperature | Ambient air temperature (K) |
| Process temperature | Operating temperature (K) |
| Rotational speed | Speed of rotation (rpm) |
| Torque | Rotational torque (Nm) |
| Tool wear | Tool wear time (min) |

Identifier columns and failure-mode indicators were excluded from the final model inputs to avoid data leakage.

## Project Workflow

### 1. Data Understanding and EDA
- Dataset inspection and data quality checks
- Missing value and duplicate analysis
- Exploratory data analysis
- Feature relationships and failure distribution analysis

### 2. Data Preparation
- Selection of five operational features
- Stratified 80:20 train-test split
- Feature scaling using StandardScaler
- Handling of class imbalance

### 3. Model Development and Comparison

Four classification algorithms were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

Five sampling strategies were investigated:

- No Sampling
- Random Oversampling
- SMOTE
- Borderline-SMOTE
- SMOTE-ENN

A total of 20 model-sampling combinations were evaluated using a consistent experimental setup.

### 4. Model Validation and Optimization
- Stratified 5-Fold Cross-Validation
- Precision, Recall, F1-score, ROC-AUC and Average Precision evaluation
- RandomizedSearchCV for hyperparameter optimization
- Comparison of original and tuned models
- Confusion matrix analysis

### 5. Deployment
- Final model selection
- Model serialization using Joblib
- Interactive Streamlit application for machine failure prediction

## Model Evaluation

The project evaluates models using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision (AP)
- Confusion matrices

### Initial Model Performance

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 82.10% | 14.11% | 83.82% | 24.15% |
| Decision Tree (Balanced) | 92.75% | 30.85% | 91.18% | 46.00% |
| Decision Tree (SMOTE) | 91.00% | 25.65% | 86.76% | 39.60% |

*Metrics refer to the Failure class (1) on the initial holdout evaluation.*

### Cross-Validation Results

Selected model-sampling combinations were further evaluated using Stratified 5-Fold Cross-Validation.

| Model Combination | Mean F1-score | Mean Recall | Mean Precision |
|---|---:|---:|---:|
| Random Forest – No Sampling | 71.19% | 60.15% | 87.70% |
| Random Forest – Random Oversampling | 69.39% | 62.03% | 79.40% |
| XGBoost – Borderline-SMOTE | 68.99% | 76.75% | 62.76% |
| XGBoost – No Sampling | 68.20% | 60.15% | 79.16% |
| XGBoost – SMOTE-ENN | 53.26% | 86.00% | 38.62% |

### Hyperparameter Tuning

RandomizedSearchCV was used to optimize the Random Forest and XGBoost models.

| Model | Original CV F1 | Tuned CV F1 |
|---|---:|---:|
| Random Forest – No Sampling | 71.19% | 70.77% |
| XGBoost – Borderline-SMOTE | 68.99% | 71.70% |

Tuned XGBoost achieved the highest cross-validation F1-score among the four original and tuned candidates.

### Final Model Comparison

The tuned models were evaluated on the held-out test set.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Random Forest – Original | 98.45% | 86.27% | 64.71% | 73.95% |
| Random Forest – Tuned | 98.50% | 86.54% | 66.18% | 75.00% |
| XGBoost – Original | 97.85% | 65.06% | 79.41% | 71.52% |
| **XGBoost – Tuned** | **98.25%** | **71.43%** | **80.88%** | **75.86%** |

**Selected Model: Tuned XGBoost + Borderline-SMOTE**

The tuned XGBoost model achieved the highest F1-score and recall among the final candidates.

Its confusion matrix showed:

- True Negatives: 1,910
- False Positives: 22
- False Negatives: 13
- True Positives: 55

The model detected 55 out of 68 actual failures in the test set.

*Note: The holdout test set was used during earlier model comparisons, so these results should be treated as development-stage evaluation rather than an independent final performance estimate.*

## Streamlit Application

An interactive Streamlit application allows users to enter machine operating measurements and receive a machine failure prediction.

### Input Features

- Air temperature (K)
- Process temperature (K)
- Rotational speed (rpm)
- Torque (Nm)
- Tool wear (min)

### Application Features

- Interactive numerical input fields
- Machine failure / no-failure classification
- Model-estimated failure score
- Display of entered machine measurements

### Model Deployment

The final tuned XGBoost pipeline is saved using Joblib:

`machine_failure_xgboost_tuned.pkl`

The complete preprocessing and prediction pipeline is loaded directly into the Streamlit application.

## Run Locally

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/industrial-machine-failure-prediction.git
cd industrial-machine-failure-prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

## Project Structure

```text
industrial-machine-failure-prediction/
│
├── Data/
│   └── ai4i2020.csv
│
├── screenshots/
│
├── 01_data_understanding_eda.ipynb
├── 02_model_training_evaluation.ipynb
├── 03_decision_tree_model.ipynb
├── 04_model_and_sampling_comparison.ipynb
│
├── app.py
├── machine_failure_model.pkl
├── machine_failure_xgboost_tuned.pkl
│
├── sampling_model_comparison.csv
├── cross_validation_results.csv
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Limitations

- The dataset contains a highly imbalanced target variable.
- False-positive and false-negative predictions remain important considerations.
- The dataset is synthetic and may not fully represent real industrial operating conditions.
- Model-estimated failure scores are not necessarily calibrated real-world failure probabilities.
- Further validation using real industrial data is necessary before practical deployment.

## Future Improvements

- Classification threshold optimization
- Further model calibration and validation
- Additional ensemble learning experiments
- Feature importance and model interpretability using SHAP
- Improved Streamlit dashboard and visualization
- Evaluation using real-world industrial sensor data

## References

- [UCI Machine Learning Repository – AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

---

**Technologies:** Python | Pandas | NumPy | Scikit-learn | XGBoost | Imbalanced-learn | Matplotlib | Seaborn | Streamlit

*Machine Learning | Predictive Maintenance | Classification*
