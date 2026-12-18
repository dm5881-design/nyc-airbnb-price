"""Cleaning + feature steps shared by the EDA and modeling notebooks."""
import numpy as np
import pandas as pd

DATA_PATH = "data/AB_NYC_2019.csv"
MAX_PRICE = 1000  # drop the crazy high listings (about the top 0.5%)


def load_raw(path=DATA_PATH):
    return pd.read_csv(path)


def clean(df):
    df = df.copy()
    # $0 listings are errors, and a few listings ask $1000-$10000 a night
    df = df[(df["price"] > 0) & (df["price"] <= MAX_PRICE)]
    # minimum nights above a year doesn't make sense
    df = df[df["minimum_nights"] <= 365]
    # no reviews -> reviews_per_month is NaN, it should really be 0
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0)
    # turn last_review date into "days since last review" (as of the scrape, July 2019)
    last = pd.to_datetime(df["last_review"])
    scrape_date = last.max()
    df["days_since_review"] = (scrape_date - last).dt.days
    # never reviewed -> treat as a very long time ago
    df["days_since_review"] = df["days_since_review"].fillna(df["days_since_review"].max() + 1)
    df["log_price"] = np.log(df["price"])
    return df.reset_index(drop=True)


NUMERIC = [
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "availability_365",
    "calculated_host_listings_count",
    "days_since_review",
]
CATEGORICAL = ["neighbourhood_group", "room_type"]
LOCATION = ["latitude", "longitude"]


def top_neighbourhoods(df, n=30):
    """Keep the n most common neighbourhoods, everything else becomes 'Other'."""
    top = df["neighbourhood"].value_counts().index[:n]
    return df["neighbourhood"].where(df["neighbourhood"].isin(top), "Other")
