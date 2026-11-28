# shared preprocessing logic used by both train_model.py and app.py

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COL = "satisfaction"
POSITIVE_LABEL = "satisfied"

CAT_COLS = ["Gender", "Customer Type", "Type of Travel", "Class"]

RATING_COLS = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
]

FLAG_MAP = {
    "Inflight wifi service": "wifi_na",
    "Departure/Arrival time convenient": "time_convenient_na",
    "Ease of Online booking": "online_booking_na",
    "Online boarding": "online_boarding_na",
    "Leg room service": "leg_room_na",
    "Food and drink": "food_na",
}

FLAG_COLS = list(FLAG_MAP.values())

NUM_COLS = [
    "Age",
    "Flight Distance",
    *RATING_COLS,
    "Arrival Delay in Minutes",
]

RAW_FEATURE_COLS = [
    "Gender",
    "Customer Type",
    "Age",
    "Type of Travel",
    "Class",
    "Flight Distance",
    *RATING_COLS,
    "Arrival Delay in Minutes",
]

FEATURE_COLS = [*RAW_FEATURE_COLS, *FLAG_COLS]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    # clean raw dataset: drop id columns, impute arrival delay, add NA flags
    out = df.copy()
    # 1. Remove row-number / identifier columns if present
    out = out.drop(columns=["Unnamed: 0", "id"], errors="ignore")

    # 2. Fill missing arrival delay with departure delay when available, else 0
    if "Arrival Delay in Minutes" not in out.columns:
        out["Arrival Delay in Minutes"] = 0.0
    if "Departure Delay in Minutes" in out.columns:
        mask = out["Arrival Delay in Minutes"].isna()
        out.loc[mask, "Arrival Delay in Minutes"] = out.loc[
            mask, "Departure Delay in Minutes"
        ]
    out["Arrival Delay in Minutes"] = out["Arrival Delay in Minutes"].fillna(0.0)

    # 3. Drop highly collinear departure delay
    out = out.drop(columns=["Departure Delay in Minutes"], errors="ignore")

    # 4. Flag "not applicable" (rating == 0) for rating columns with meaningful zeros
    for col, flag in FLAG_MAP.items():
        out[flag] = (out[col] == 0).astype(int)

    return out


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    # prepare df and return (X, y)
    prepared = prepare(df)
    y = (prepared[TARGET_COL] == POSITIVE_LABEL).astype(int)
    X = prepared[FEATURE_COLS]
    return X, y


def prepare_inference_frame(df: pd.DataFrame) -> pd.DataFrame:
    # prepare a single-row input for model.predict_proba
    prepared = prepare(df)
    return prepared[FEATURE_COLS]


def build_linear_preprocessor() -> ColumnTransformer:
    # one-hot for categoricals + StandardScaler for numerics (used for LR)
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def build_tree_preprocessor() -> ColumnTransformer:
    # only one-hot for categoricals; numerics stay as-is for tree splits
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CAT_COLS),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
