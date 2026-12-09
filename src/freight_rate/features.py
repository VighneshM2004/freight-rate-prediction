"""Feature engineering.

Design decisions (see docs/report.md for evidence):
  * No city-name features. 8 cities in validation (12% of rows) never appear in training, so
    location is represented by coordinates, which generalise to unseen cities.
  * No absolute-time features (month, day-of-year). Validation (Nov-Dec) lies outside the
    training range (Jan-Oct); trees cannot extrapolate them. Seasonality is carried by
    market_index instead, which is observed for every prediction date.
  * market_index is mostly a daily market-level signal (within-day std 0.025 vs. 0.168 overall).
    Its daily mean is a de-noised version and fills missing per-row values.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from .cleaning import clean_features

EARTH_RADIUS_MILES = 3958.8

MODEL_FEATURES = [
    "distance", "log_distance", "haversine_miles", "circuity",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "delta_lat", "delta_lon", "bearing_sin", "bearing_cos",
    "equipment", "weight", "weight_was_negative", "weight_is_capped", "weight_was_missing",
    "market_index", "market_index_day", "market_index_was_missing",
    "quote_signal", "day_of_week",
]
CATEGORICAL_FEATURES = ["equipment"]


def haversine_miles(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def bearing_radians(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    x = np.sin(lon2 - lon1) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    return np.arctan2(x, y)


@dataclass
class MarketCalendar:
    """Daily market context built from feature columns only (never labels).

    Built from every frame available at prediction time (train + validation features), which
    is legitimate: market_index and quote_signal are inputs, not targets.
    """

    market_index: pd.Series = field(default_factory=pd.Series)
    quote_signal: pd.Series = field(default_factory=pd.Series)

    @classmethod
    def from_frames(cls, *frames: pd.DataFrame) -> "MarketCalendar":
        df = pd.concat([f[[C.DATE_COL, "market_index", "quote_signal"]] for f in frames], ignore_index=True)
        g = df.groupby(df[C.DATE_COL].dt.normalize())
        return cls(market_index=g["market_index"].mean(), quote_signal=g["quote_signal"].median())

    def market_index_for(self, dates: pd.Series) -> pd.Series:
        return dates.dt.normalize().map(self.market_index)

    def quote_signal_for(self, dates: pd.Series) -> pd.Series:
        return dates.dt.normalize().map(self.quote_signal)


@dataclass
class FeatureBuilder:
    """Fit on training rows (imputation statistics), then transform any frame."""

    weight_median_: dict | None = None
    market_index_median_: float | None = None
    quote_signal_median_: float | None = None

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        clean = clean_features(df)
        self.weight_median_ = clean.groupby("equipment")["weight"].median().to_dict()
        self.market_index_median_ = float(clean["market_index"].median())
        self.quote_signal_median_ = float(clean["quote_signal"].median())
        return self

    def transform(self, df: pd.DataFrame, market: MarketCalendar) -> pd.DataFrame:
        if self.weight_median_ is None:
            raise RuntimeError("FeatureBuilder must be fitted first")
        x = clean_features(df)

        x["weight"] = x["weight"].fillna(x["equipment"].map(self.weight_median_))

        day_mi = market.market_index_for(x[C.DATE_COL])
        x["market_index_day"] = day_mi.fillna(self.market_index_median_)
        x["market_index"] = x["market_index"].fillna(x["market_index_day"])
        x["quote_signal"] = x["quote_signal"].fillna(self.quote_signal_median_)

        x["haversine_miles"] = haversine_miles(x.pickup_lat, x.pickup_lon, x.delivery_lat, x.delivery_lon)
        x["circuity"] = x["distance"] / x["haversine_miles"].clip(lower=1.0)
        x["log_distance"] = np.log(x["distance"])
        x["delta_lat"] = x["delivery_lat"] - x["pickup_lat"]
        x["delta_lon"] = x["delivery_lon"] - x["pickup_lon"]
        b = bearing_radians(x.pickup_lat, x.pickup_lon, x.delivery_lat, x.delivery_lon)
        x["bearing_sin"], x["bearing_cos"] = np.sin(b), np.cos(b)

        x["day_of_week"] = x[C.DATE_COL].dt.dayofweek.astype(np.int8)
        x["equipment"] = pd.Categorical(x["equipment"], categories=list(C.EQUIPMENT_TYPES))
        return x[MODEL_FEATURES]
