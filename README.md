
# Airline Passenger Satisfaction Prediction and Analysis

## Project Overview

This project investigates the factors influencing airline passenger satisfaction using exploratory data analysis and machine learning techniques. The objective is to analyse passenger characteristics, travel information, and service ratings to identify patterns associated with satisfaction.

The project focuses on a binary classification task to predict whether a passenger is satisfied or neutral/dissatisfied. In addition, K-Means clustering is used to explore passenger segments based on selected travel characteristics and service ratings.

The project is developed as part of the Machine Learning course at DHBW Mosbach.

## Dataset

The project uses the Airline Passenger Satisfaction dataset, which contains information about passenger demographics, travel details, service ratings, flight distance, flight delays, and satisfaction levels.

The dataset includes separate training and testing files. The training dataset contains the target variable `satisfaction`, while the testing dataset is reserved for model evaluation.

Before model development, the dataset is examined to understand its structure, data types, missing values, duplicate records, feature distributions, and target distribution.

## Methodology

The project follows a machine learning workflow consisting of exploratory data analysis, data preprocessing, feature engineering, model development, and evaluation.

Logistic Regression is used as the baseline classification model, while Random Forest is developed as the advanced model. The models are compared using appropriate evaluation metrics, and hyperparameter tuning is applied to investigate potential performance improvements.

K-Means clustering is used to identify passenger segments based on selected features. The resulting clusters are analysed to understand differences in passenger characteristics and service ratings.

## Technology Stack

- **Programming:** Python
- **Data Processing:** Pandas, NumPy
- **Data Visualisation:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Application:** Streamlit
- **Version Control:** Git, GitHub
- **Deployment:** Streamlit Community Cloud

## Repository Structure

The repository contains the dataset, Jupyter notebooks, application source code, and project documentation.

The notebooks document the exploratory data analysis, preprocessing, feature engineering, classification models, model evaluation, and clustering analysis.

The Streamlit application provides an interactive interface for presenting the project results and exploring the implemented machine learning functionality.

## Results

The best classification model is **Random Forest (Tuned)**, achieving 96.4% accuracy, F1-score of 0.959, and ROC-AUC of 0.9947 on the held-out test set. Key predictors are Online boarding, Inflight wifi service, Type of Travel, and Travel Class. K-Means clustering identifies distinct passenger segments that align with these drivers.

## Team Contributions

| Team Member | Responsibilities |
|---|---|
| techGirl0 | Problem formulation, EDA, data preprocessing & feature engineering, baseline Logistic Regression model, Decision Tree and Random Forest models, hyperparameter tuning (GridSearchCV / RandomizedSearchCV), final model evaluation, K-Means clustering, notebook write-up |
| Teammate | Streamlit application (`app.py`), model training pipeline (`train_model.py`), preprocessing module (`src/preprocessing.py`), model serialisation and artifact export, Streamlit deployment |

Task ownership is also visible in the GitHub commit history and branch structure of this repository.


