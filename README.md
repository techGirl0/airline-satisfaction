
# Airline Passenger Satisfaction Prediction and Analysis

A machine learning project developed as part of the Data Science course at DHBW Mosbach.

## Project Overview

This project investigates the factors associated with airline passenger satisfaction and predicts whether a passenger is satisfied or neutral/dissatisfied based on passenger characteristics, travel information, service ratings, and flight delays.

The project includes exploratory data analysis, data preprocessing, feature engineering, classification, hyperparameter tuning, model evaluation, and passenger segmentation using K-Means clustering.

Logistic Regression serves as the baseline model, while Decision Tree and Random Forest are evaluated and optimized for improved predictive performance. The tuned Random Forest achieves the highest test accuracy of 96.40%.

The complete analysis, methodology, visualizations, and evaluation results are documented in the Jupyter Notebook and presented through an interactive Streamlit application.

## Live Application

The application is deployed on Streamlit Community Cloud and can be accessed without local installation.

[Open Airline Passenger Satisfaction App](https://airline-satisfaction01.streamlit.app/)

The application allows users to:

- Predict passenger satisfaction using individual passenger inputs.
- Explore passenger characteristics and service ratings.
- Compare classification models and evaluation metrics.
- Explore passenger segments identified through K-Means clustering.

## Dataset

The Airline Passenger Satisfaction dataset contains 129,880 passenger records.

| Dataset | File | Records |
|---|---|---:|
| Training set | `data/train.csv` | 103,904 |
| Test set | `data/test.csv` | 25,976 |

The dataset includes passenger demographics, travel characteristics, service ratings, flight delays, and a binary satisfaction label.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas, NumPy | Data processing and analysis |
| Matplotlib, Seaborn | Data visualization |
| Scikit-learn | Machine learning and model evaluation |
| Joblib | Model serialization |
| Streamlit | Interactive web application |
| Git, GitHub | Version control |
| Streamlit Community Cloud | Deployment |

## Repository Structure

```text
airline-satisfaction/
├── data/
│   ├── train.csv
│   └── test.csv
├── notebooks/
│   └── Airline_Passenger_Satisfaction_Prediction_and_Analysis.ipynb
├── models/
│   ├── rf_tuned_pipeline.joblib
│   └── model_metrics.json
├── src/
│   ├── __init__.py
│   └── preprocessing.py
├── .streamlit/
│   └── config.toml
├── app.py
├── train_model.py
├── requirements.txt
└── README.md
```

| File or Directory | Description |
|---|---|
| `data/` | Original training and test datasets |
| `notebooks/` | Complete data analysis, model development, and evaluation |
| `models/` | Trained model and evaluation results |
| `src/preprocessing.py` | Shared preprocessing and feature engineering functions |
| `train_model.py` | Model training and artifact generation |
| `app.py` | Interactive Streamlit application |
| `.streamlit/` | Application configuration |
| `requirements.txt` | Required Python dependencies |

## Installation and Setup

### Prerequisites

- Python 3.9 or later
- Git
- Jupyter Notebook or VS Code for executing the notebook

### 1. Clone the Repository

```bash
git clone https://github.com/techGirl0/airline-satisfaction.git
cd airline-satisfaction
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Execution Order

The project can be executed in the following order to reproduce the complete workflow.

### Step 1: Run the Jupyter Notebook

Open:

```text
notebooks/Airline_Passenger_Satisfaction_Prediction_and_Analysis.ipynb
```

Execute the notebook cells sequentially to reproduce the data exploration, preprocessing, feature engineering, model training, evaluation, and clustering analysis.

### Step 2: Train the Models (Optional)

From the project root directory, execute:

```bash
python train_model.py
```

This script trains the classification models and exports the trained model and evaluation artifacts to the `models/` directory.

For a faster execution without cross-validation:

```bash
python train_model.py --skip-cv
```

The repository already includes trained model artifacts. This step is therefore only necessary when retraining the models or reproducing the training process.

### Step 3: Run the Streamlit Application

From the project root directory, execute:

```bash
streamlit run app.py
```

Once the application is running, open:

[http://localhost:8501](http://localhost:8501)

The application uses the existing trained model and shared preprocessing functions. Running the notebook or retraining the models is not required if the saved artifacts are available.

## Usage Example

To generate a passenger satisfaction prediction:

1. Open the Streamlit application.
2. Navigate to the Predict Satisfaction page.
3. Enter passenger characteristics, travel details, service ratings, and flight delays.
4. Submit the input to generate a prediction.
5. View the predicted satisfaction class and its associated probability.

The remaining application pages provide access to data exploration, model comparisons, evaluation visualizations, and passenger segmentation results.


Data Science — DHBW Mosbach, 2026.
