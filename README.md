# Airline Passenger Satisfaction — Prediction and Analysis

Machine learning project developed as part of the Data Science course at DHBW Mosbach.

Live application: [https://airline-satisfaction01.streamlit.app/](https://airline-satisfaction01.streamlit.app/)

## 1. Project Overview

This project analyses the Airline Passenger Satisfaction dataset to understand what drives passenger satisfaction and to build a classifier that predicts it. Five classification models are compared, from a Logistic Regression baseline to a tuned Random Forest. K-Means clustering is used separately to identify natural passenger segments without relying on the satisfaction label.

## 2. Dataset

The dataset contains survey responses from 129,880 airline passengers split into training and test files.

| File | Rows |
|---|---|
| `data/train.csv` | 103,904 |
| `data/test.csv` | 25,976 |

Each row contains passenger demographics, travel details, 14 service ratings (1–5), flight delay information, and a binary satisfaction label (`"satisfied"` / `"neutral or dissatisfied"`). The training set has 43.3% satisfied and 56.7% neutral or dissatisfied passengers.

## 3. Methodology

**EDA** covers target distribution, satisfaction rates by travel class, travel type, customer type, and gender, service rating comparisons, numerical distributions, and a correlation matrix.

**Preprocessing** drops identifier columns, imputes 310 missing arrival delay values from departure delay (correlation 0.96), drops departure delay to avoid multicollinearity, and adds binary N/A flag columns for the six service ratings that use 0 to mean "not applicable".

**Feature engineering** one-hot encodes categorical features. `Class` is encoded as three binary columns rather than ordinal because the satisfaction gap between categories is unequal. Logistic Regression uses `StandardScaler` on numerical features; tree-based models do not.

**Classification** trains five scikit-learn pipelines: Logistic Regression, Decision Tree (default and GridSearchCV-tuned), and Random Forest (default and RandomizedSearchCV-tuned). All models are evaluated with 5-fold Stratified Cross-Validation on the training set; the test set is held out for final evaluation.

**Clustering** applies K-Means to 17 standardised features (14 service ratings, age, flight distance, arrival delay). The optimal k is selected using the elbow method and silhouette scores over k = 2–7. PCA is used for 2D visualisation only.

## 4. Technology Stack

- Python 3.9+
- pandas, NumPy — data processing
- scikit-learn — machine learning pipelines, cross-validation, clustering
- joblib — model serialisation
- matplotlib, seaborn — visualisation
- Streamlit — interactive web application
- Streamlit Community Cloud — deployment

## 5. Repository Structure

```
airline-satisfaction/
├── app.py                  # Streamlit application (five pages)
├── train_model.py          # Trains all five models and exports artifacts
├── requirements.txt
├── .streamlit/
│   └── config.toml
├── data/
│   ├── train.csv
│   └── test.csv
├── models/
│   ├── rf_tuned_pipeline.joblib
│   └── model_metrics.json
├── notebooks/
│   └── Airline_Passenger_Satisfaction_Prediction_and_Analysis.ipynb
└── src/
    ├── __init__.py
    └── preprocessing.py    # Shared preprocessing used by the notebook, training script and app
```

## 6. Installation and Setup

```bash
git clone https://github.com/techGirl0/airline-satisfaction
cd airline-satisfaction

python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## 7. Execution Order and Usage

**1. Notebook** — open `notebooks/Airline_Passenger_Satisfaction_Prediction_and_Analysis.ipynb` in Jupyter and run cells in order. The notebook reads data from `../data/` using relative paths and imports `src/preprocessing.py`.

**2. Training script** (optional) — pre-built artifacts are already in the repository. Run this only to retrain from scratch.

```bash
python train_model.py          # full run with 5-fold cross-validation (~15–25 min)
python train_model.py --skip-cv  # faster run without CV
```

**3. Streamlit application**

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501` with five pages: Home, Predict Satisfaction, Model Comparison, Data Explorer, and Passenger Clusters.

## 8. Results

| Model | Test Accuracy | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Logistic Regression | 90.19% | 0.8883 | 0.9651 | 0.9583 |
| Decision Tree | 94.57% | 0.9383 | 0.9451 | 0.9065 |
| Decision Tree (Tuned) | 94.90% | 0.9409 | 0.9906 | 0.9887 |
| Random Forest | 96.25% | 0.9567 | 0.9939 | 0.9929 |
| **Random Forest (Tuned)** | **96.40%** | **0.9584** | **0.9948** | **0.9940** |

Logistic Regression plateaus at 90% regardless of regularisation strength, confirming non-linear interactions in the data. Pruning the Decision Tree reduced it from 3,982 to 417 leaves and raised ROC-AUC from 0.9451 to 0.9906. Random Forest (Tuned) is the best model overall (OOB accuracy 96.44%). Permutation importance identifies `Inflight wifi service` and `Type of Travel` as the two strongest predictors. K-Means clustering finds the same structure: Business Class and business travel segments have consistently higher satisfaction and service ratings than Economy and personal travel segments.
