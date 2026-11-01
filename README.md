# Industrial Machine Failure Risk Prediction Using Machine Learning

## 1. Project Overview

This project uses Machine Learning to classify whether industrial equipment operating measurements are associated with a recorded machine failure.

A Decision Tree Classifier is trained using the AI4I 2020 Predictive Maintenance Dataset. A Streamlit web application allows users to enter machine measurements and receive a model prediction.

**Project Type:** Machine Learning — Classification

**Algorithm:** Decision Tree Classifier

**Interface:** Streamlit

## 2. Objectives

- Explore and understand the dataset.
- Perform Exploratory Data Analysis (EDA).
- Train a Decision Tree classification model.
- Evaluate model performance using classification metrics.
- Develop an interactive application for predictions.

## 3. Dataset

**Dataset:** AI4I 2020 Predictive Maintenance Dataset

**Source:** UCI Machine Learning Repository

https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

The dataset contains 10,000 records and 14 columns. It is a synthetic dataset designed to represent predictive maintenance data.

## 4. Features Used

The model uses five input features:

- Air temperature (K)
- Process temperature (K)
- Rotational speed (rpm)
- Torque (Nm)
- Tool wear (minutes)

**Target variable:** `Machine failure`

- `0` — No recorded failure
- `1` — Recorded failure

Identifier columns and failure-mode indicator columns are excluded from the model inputs.

## 5. Exploratory Data Analysis

EDA included:

- Dataset structure and data type inspection.
- Missing-value checks.
- Descriptive statistics.
- Target-class distribution analysis.
- Histograms and box plots.
- Correlation heatmap.

The dataset contains 9,661 non-failure records and 339 failure records, making the target class imbalanced.

## 6. Model Development

A Decision Tree Classifier was trained using an 80/20 train-test split.

- Training records: 8,000
- Testing records: 2,000
- Maximum tree depth: 5
- Class weighting: Balanced
- Random state: 42

The model was evaluated using accuracy, precision, recall, F1-score, a confusion matrix, and a classification report.

### Model Results

| Metric | Score |
|---|---:|
| Accuracy | 93% |
| Failure precision | 31% |
| Failure recall | 91% |
| Failure F1-score | 46% |

The model detected 62 of the 68 failure records in the test set, with 139 false-positive predictions.

These results indicate that the model identifies many recorded failures but also produces false alarms.

## 7. Streamlit Application

The Streamlit application allows users to:

1. Enter five machine operating measurements.
2. Submit the measurements to the trained model.
3. View the predicted failure class.
4. View the model-estimated failure score.
5. Review the entered measurements.

## 8. Project Structure

```text
industrial-machine-failure-prediction/
│
├── Data/
│   └── ai4i2020.csv
│
├── 01_data_understanding_and_eda.ipynb
├── 02_model_training_and_evaluation.ipynb
├── 03_decision_tree_model.ipynb
├── app.py
├── machine_failure_model.pkl
├── requirements.txt
└── README.md
```

Notebook filenames may differ depending on the final project organization.

## 9. Installation and Usage

### Step 1: Clone or download the repository

Download the project files and open the project directory in VS Code.

### Step 2: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 3: Run the Streamlit application

```bash
python -m streamlit run app.py
```

Open the local address displayed in the terminal if the application does not open automatically.

Ensure that `machine_failure_model.pkl` is in the same directory as `app.py`.

## 10. Limitations

- The dataset is synthetic and does not establish real-world industrial performance.
- The target classes are imbalanced.
- The model produces false-positive and false-negative predictions.
- The model-estimated failure score is not a calibrated probability of real-world failure.
- The application is an educational prototype and should not be used as a standalone industrial maintenance decision system.

## 11. Conclusion

This project demonstrates an end-to-end Machine Learning workflow, including data exploration, feature selection, model training, evaluation, and deployment through a Streamlit application.

The results illustrate how a Decision Tree Classifier can identify patterns associated with recorded machine failures while also highlighting the importance of evaluating precision, recall, and false alarms.