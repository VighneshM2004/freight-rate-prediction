"""Inference: final validation predictions and the fixed December chart inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .features import MarketCalendar
from .models import RateModel


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """City -> (lat, lon) lookup from pickup and delivery columns. Coordinates are unique per city."""
    parts = []
    for f in frames:
        parts.append(f[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1))
        parts.append(f[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    coords = pd.concat(parts).drop_duplicates()
    if coords["city"].duplicated().any():
        raise ValueError("inconsistent coordinates for some cities")
    return coords.set_index("city")


def build_december_features(december: pd.DataFrame, coords: pd.DataFrame, market: MarketCalendar) -> pd.DataFrame:
    """Complete the December inputs, which omit coordinates and market context.

    * Coordinates: looked up from the city table.
    * market_index / quote_signal: the daily mean / median of the same-day loads in
      validation.csv (feature columns only). Only the date varies in the chart, so these daily
      market values are what legitimately drive the day-to-day shape.
    """
    out = december.copy()
    for side in ("pickup", "delivery"):
        missing = set(out[side]) - set(coords.index)
        if missing:
            raise ValueError(f"no coordinates for {side} cities {sorted(missing)}")
        out[f"{side}_lat"] = out[side].map(coords["lat"])
        out[f"{side}_lon"] = out[side].map(coords["lon"])
    out["market_index"] = market.market_index_for(out[C.DATE_COL])
    out["quote_signal"] = market.quote_signal_for(out[C.DATE_COL])
    if out[["market_index", "quote_signal"]].isna().any().any():
        raise ValueError("market context missing for some December dates")
    return out


def predict_validation(model: RateModel, validation: pd.DataFrame, template: pd.DataFrame, market: MarketCalendar) -> pd.DataFrame:
    preds = pd.Series(model.predict(validation, market), index=validation[C.ID_COL].to_numpy())
    out = template[[C.ID_COL]].copy()
    out["predicted_rate"] = out[C.ID_COL].map(preds).round(2)
    if out["predicted_rate"].isna().any():
        raise ValueError("template contains load_ids absent from validation.csv")
    if not np.isfinite(out["predicted_rate"]).all() or (out["predicted_rate"] <= 0).any():
        raise ValueError("invalid predictions produced")
    return out


def predict_december(model: RateModel, december: pd.DataFrame, coords: pd.DataFrame, market: MarketCalendar) -> pd.DataFrame:
    feats = build_december_features(december, coords, market)
    out = december.copy()
    out["predicted_rate"] = np.round(model.predict(feats, market), 2)
    out[C.DATE_COL] = out[C.DATE_COL].dt.strftime("%Y-%m-%d")
    return out[C.DECEMBER_COLUMNS]
