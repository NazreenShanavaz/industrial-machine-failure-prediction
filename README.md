# Industrial Machine Failure Prediction

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=flat-square&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![SMOTE](https://img.shields.io/badge/Imbalanced--learn-SMOTE-9B59B6?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-Predictive%20Maintenance-2E8B57?style=flat-square)

## Overview

A machine learning project that predicts industrial machine failures using operational sensor measurements. The project explores data analysis, classification models, class imbalance handling, model evaluation, and an interactive prediction application.

The objective is to identify potential failure conditions and support predictive maintenance decisions.

## Dataset

**AI4I 2020 Predictive Maintenance Dataset — UCI Machine Learning Repository**

- 10,000 records
- 14 original features
- Binary classification
- Target: `Machine failure` (0 = No Failure, 1 = Failure)

### Selected Features

| Feature | Description |
|---|---|
| Air temperature | Ambient air temperature (K) |
| Process temperature | Operating temperature (K) |
| Rotational speed | Speed of rotation (rpm) |
| Torque | Rotational torque (Nm) |
| Tool wear | Tool wear time (min) |

Identifier columns and failure-mode indicators were excluded from the final model inputs.

## Workflow

- Data understanding and quality checks
- Exploratory data analysis (EDA)
- Feature selection
- Stratified train-test split
- Logistic Regression and Decision Tree modeling
- Class imbalance handling using class weights
- SMOTE oversampling experiment
- Model evaluation and comparison
- Streamlit application development

## Model Results

Models were evaluated using accuracy, precision, recall, F1-score, and confusion matrices.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 82.10% | 14.11% | 83.82% | 24.15% |
| Decision Tree (Balanced) | 92.75% | 30.85% | 91.18% | 46.00% |
| Decision Tree (SMOTE) | 91.00% | 25.65% | 86.76% | 39.60% |

*Metrics refer to the Failure class (1).*

### Key Findings

- The original Decision Tree achieved the strongest performance among the reported models.
- Class weighting improved the model's ability to identify minority-class failures.
- SMOTE balancing did not improve performance in this experiment.
- The models achieved high failure recall but relatively low precision, resulting in false-positive predictions.

## Streamlit Application

An interactive application allows users to enter machine operating measurements and receive a machine failure prediction along with a model-estimated failure score.

### Inputs

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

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
streamlit run app.py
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
│
├── app.py
├── machine_failure_model.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## Limitations

- Highly imbalanced failure data.
- False-positive predictions remain a challenge.
- The dataset is synthetic and may not fully represent real industrial operating conditions.
- Model-estimated failure scores are not calibrated real-world failure probabilities.

## Future Improvements

- Explore additional sampling techniques.
- Optimize classification thresholds.
- Perform hyperparameter tuning.
- Evaluate ensemble models.
- Improve precision while maintaining failure detection.
- Validate using real industrial data.

## References

- [UCI Machine Learning Repository – AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

---

*Machine Learning | Predictive Maintenance | Classification*
