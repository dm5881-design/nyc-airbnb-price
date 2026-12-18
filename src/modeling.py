"""
modeling.py
Feature matrix, train/test split, and the model helpers used in 02_modeling.ipynb
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

RANDOM_STATE = 27  # my birthday :)

NUMERIC_FEATURES = [
    "latitude", "longitude", "dist_times_sq_km",
    "minimum_nights", "number_of_reviews", "reviews_per_month",
    "calculated_host_listings_count", "availability_365",
    "days_since_review", "has_reviews", "is_blocked", "multi_host",
    "name_luxury", "name_cozy", "name_studio", "name_loft", "name_view", "name_len",
]
CATEGORICAL_FEATURES = ["neighbourhood_group", "room_type", "neighbourhood_top"]

# neighbourhoods with fewer listings than this get lumped into "Other"
MIN_NEIGHBOURHOOD_COUNT = 100


def build_xy(df):
    """returns X (one hot encoded) and y = log(price)"""
    df = df.copy()
    counts = df["neighbourhood"].value_counts()
    keep = counts[counts >= MIN_NEIGHBOURHOOD_COUNT].index
    df["neighbourhood_top"] = df["neighbourhood"].where(df["neighbourhood"].isin(keep), "Other")

    X = pd.get_dummies(
        df[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
        columns=CATEGORICAL_FEATURES,
        drop_first=True,
        dtype=int,
    )
    y = df["log_price"]
    return X, y


def split(X, y, test_size=0.2):
    return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE)


def evaluate(name, y_true_log, y_pred_log):
    """metrics in dollars (what people care about) + R2 on the log scale"""
    true_d = np.exp(y_true_log)
    pred_d = np.exp(y_pred_log)
    return {
        "model": name,
        "RMSE ($)": np.sqrt(mean_squared_error(true_d, pred_d)),
        "MAE ($)": mean_absolute_error(true_d, pred_d),
        "Median abs error ($)": np.median(np.abs(true_d - pred_d)),
        "R2 (log price)": r2_score(y_true_log, y_pred_log),
        "R2 ($)": r2_score(true_d, pred_d),
    }
