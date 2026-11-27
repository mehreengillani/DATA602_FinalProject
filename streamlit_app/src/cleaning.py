"""
Cleaning pipeline for the Airbnb site/hotel dataset (Kaggle: willianoliveiragibin/airbnb-site-hotel).

Version 2 of the DATA 602 cleaning notebook. The main fixes over the original:

1. European decimals ("22,85714286") are parsed for EVERY numeric column, including price.
   The original `pd.to_numeric(price, errors="coerce")` silently turned ~23% of prices
   (mostly Tokyo, Hong Kong and Taipei) into NaN, which were then imputed.
2. The target (price) is never imputed; rows with no price are dropped for modelling.
3. Host response / acceptance rates are already fractions ("0,9" = 90%), so they are not
   divided by 100 again.
4. bathrooms == 0 is treated as missing (Munich, Singapore and Taipei report 0 for 100% of listings).
5. room_type is decoded into labels and treated as categorical, not as a number.
6. `host since` (days) is kept as host tenure instead of being dropped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RAW_URL = (
    "https://raw.githubusercontent.com/mehreengillani/DATA602_FinalProject/"
    "refs/heads/main/Airbnb_site_hotel%20new.csv"
)

ROOM_TYPES = {1: "Shared room", 2: "Private room", 3: "Entire home/apt", 4: "Hotel room"}

CITY_NAMES = {
    "sydney": "Sydney", "tokyo": "Tokyo", "Toronto": "Toronto", "NewYork": "New York",
    "berlin": "Berlin", "Hongkong": "Hong Kong", "Amsterdam": "Amsterdam", "Munich": "Munich",
    "Dublin": "Dublin", "taipei": "Taipei", "Singapore": "Singapore",
}

EU_DECIMAL_COLS = ["price", "bathrooms", "consumer", "host response rate", "host acceptance rate"]

# Columns that carry no predictive information or identify the listing
DROP_COLS = ["id", "name", "host_name", "listing number", "sales"]

PRICE_FLOOR, PRICE_CEIL = 10, 5000  # sanity bounds (removes ~0.1% at each tail)


def eu_to_float(s: pd.Series) -> pd.Series:
    """'1,5' -> 1.5 ; '22,857' -> 22.857 ; NaN stays NaN."""
    out = pd.to_numeric(s.astype("string").str.replace(",", ".", regex=False), errors="coerce")
    return out.astype("float64")


def load_raw(path: str | None = None) -> pd.DataFrame:
    return pd.read_csv(path or RAW_URL, dtype=str)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (clean dataframe, log of what happened at each step)."""
    log: dict = {"raw_rows": len(raw), "raw_cols": raw.shape[1]}
    df = raw.copy()

    # --- 1. types -----------------------------------------------------------
    naive_na = pd.to_numeric(df["price"], errors="coerce").isna().mean()
    for c in EU_DECIMAL_COLS:
        df[c] = eu_to_float(df[c])
    log["price_missing_naive_parse"] = round(float(naive_na), 4)
    log["price_missing_true"] = round(float(df["price"].isna().mean()), 4)
    log["price_missing_by_city_naive"] = (
        pd.to_numeric(raw["price"], errors="coerce").isna().groupby(raw["city"]).mean()
        .rename(index=CITY_NAMES).round(3).to_dict()
    )

    log["price_missing_by_city_true"] = (
        df["price"].isna().groupby(raw["city"]).mean().rename(index=CITY_NAMES).round(3).to_dict()
    )

    int_cols = ["host_id", "guest favourite", "host since", "room_type", "host total listings count",
                "total reviewers number", "accommodates", "bedrooms", "beds"]
    for c in int_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["reply time", "host Certification"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # --- 2. exact duplicates (ignoring the row id) --------------------------
    before = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "id"])
    log["exact_duplicates_removed"] = before - len(df)

    # --- 3. drop unusable columns ------------------------------------------
    log["consumer_missing"] = round(float(df["consumer"].isna().mean()), 4)
    df = df.drop(columns=DROP_COLS + ["consumer"])  # consumer = rating, only exists for N. America

    # --- 4. decode / rename ------------------------------------------------
    df["city"] = df["city"].map(CITY_NAMES).fillna(df["city"])
    df["room_type"] = df["room_type"].map(ROOM_TYPES)
    # the source labels Sydney as "North America"
    log["sydney_area_fixed"] = int((df["city"].eq("Sydney") & df["area"].ne("Oceania")).sum())
    df.loc[df["city"].eq("Sydney"), "area"] = "Oceania"
    df = df.rename(columns={
        "reply time": "replies_within_day",
        "guest favourite": "guest_favourite",
        "host since": "host_days",
        "host Certification": "host_verified",
        "host total listings count": "host_listings",
        "total reviewers number": "reviews",
        "host response rate": "response_rate",
        "host acceptance rate": "acceptance_rate",
    })
    df["host_years"] = (df["host_days"] / 365.25).round(2)
    df = df.drop(columns=["host_days"])

    # --- 5. structural missing values ---------------------------------------
    zero_bath = df["bathrooms"].eq(0)
    log["bathrooms_zero_by_city"] = zero_bath.groupby(df["city"]).mean().round(3).to_dict()
    df.loc[zero_bath, "bathrooms"] = np.nan
    # 'host_verified' is 1 or missing -> treat missing as 0
    df["host_verified"] = df["host_verified"].fillna(0).astype(int)

    # --- 6. target ----------------------------------------------------------
    log["rows_missing_price"] = int(df["price"].isna().sum())
    df = df[df["price"].notna()]
    out_low = (df["price"] < PRICE_FLOOR).sum()
    out_high = (df["price"] > PRICE_CEIL).sum()
    df = df[df["price"].between(PRICE_FLOOR, PRICE_CEIL)]
    log["price_outliers_removed"] = {"below_floor": int(out_low), "above_ceiling": int(out_high),
                                     "floor": PRICE_FLOOR, "ceiling": PRICE_CEIL}
    df["log_price"] = np.log(df["price"])

    # --- 7. engineered features (kept from v1, plus a couple more) ----------
    df["is_spacious"] = ((df["bedrooms"] >= 2) & (df["bathrooms"] >= 2)).astype(int)
    df["beds_per_guest"] = (df["beds"] / df["accommodates"].clip(lower=1)).round(3)
    df["host_reliability"] = (df["response_rate"] * df["acceptance_rate"]).round(4)
    df["is_multi_host"] = (df["host_listings"] > 5).astype(int)

    df = df.reset_index(drop=True)
    log["clean_rows"] = len(df)
    log["clean_cols"] = df.shape[1]
    return df, log


# Feature sets used for modelling
NUM_FEATURES = ["accommodates", "bedrooms", "beds", "bathrooms", "reviews", "host_listings",
                "host_years", "response_rate", "acceptance_rate", "replies_within_day",
                "guest_favourite", "host_verified", "is_spacious", "beds_per_guest",
                "host_reliability", "is_multi_host"]
CAT_FEATURES = ["city", "room_type"]
FEATURES = CAT_FEATURES + NUM_FEATURES
TARGET = "log_price"
