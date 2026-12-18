"""
data_prep.py
Loading + cleaning the NYC Airbnb 2019 listings file.

I kept all the cleaning in one place so both notebooks use the exact same data.
"""

import numpy as np
import pandas as pd

RAW_PATH = "../data/AB_NYC_2019.csv"

# rules I picked after looking at the price distribution in the EDA notebook
MIN_PRICE = 10      # $0 listings are basically errors / placeholders
MAX_PRICE = 1000    # above this its mostly fake "$10,000" listings or luxury outliers
MAX_MIN_NIGHTS = 365

# Times Square, used as a "center of the city" point
TIMES_SQ = (40.7580, -73.9855)
# date the snapshot was scraped (last review in the file is 2019-07-08)
SNAPSHOT_DATE = pd.Timestamp("2019-07-08")


def load_raw(path=RAW_PATH):
    df = pd.read_csv(path, parse_dates=["last_review"])
    return df


def haversine_km(lat1, lon1, lat2, lon2):
    """distance on a sphere in km (numpy so it works on whole columns)"""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def clean(df):
    """drop junk rows and fix missing values. returns a copy"""
    df = df.copy()

    # price filter
    df = df[(df["price"] >= MIN_PRICE) & (df["price"] <= MAX_PRICE)]

    # some listings ask for 1000+ minimum nights, cap them
    df["minimum_nights"] = df["minimum_nights"].clip(upper=MAX_MIN_NIGHTS)

    # no reviews -> reviews_per_month is NaN, really it should be 0
    df["reviews_per_month"] = df["reviews_per_month"].fillna(0)

    # columns we wont use as features (ids, free text names)
    df = df.drop(columns=["id", "host_name"])

    return df.reset_index(drop=True)


def add_features(df):
    """extra columns I made from the raw ones"""
    df = df.copy()

    df["log_price"] = np.log(df["price"])

    df["dist_times_sq_km"] = haversine_km(
        df["latitude"], df["longitude"], TIMES_SQ[0], TIMES_SQ[1]
    )

    # how long since someone last reviewed (proxy for if the listing is still active)
    days = (SNAPSHOT_DATE - df["last_review"]).dt.days
    df["has_reviews"] = (df["number_of_reviews"] > 0).astype(int)
    df["days_since_review"] = days.fillna(days.max() + 1)  # never reviewed = oldest

    # availability 0 usually means calendar is blocked / inactive
    df["is_blocked"] = (df["availability_365"] == 0).astype(int)

    # "multi host" = host with more than 1 listing (could be a business)
    df["multi_host"] = (df["calculated_host_listings_count"] > 1).astype(int)

    # a few words in the title that I guessed might matter for price
    name = df["name"].fillna("").str.lower()
    for word in ["luxury", "cozy", "studio", "loft", "view"]:
        df[f"name_{word}"] = name.str.contains(word).astype(int)
    df["name_len"] = name.str.len()

    return df


def load_clean_data(path=RAW_PATH):
    """one call for the notebooks"""
    return add_features(clean(load_raw(path)))
