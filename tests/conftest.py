"""Synthetic fixtures: tests run without the (non-redistributed) assessment data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

CITIES = {
    "Alpha": (40.0, -74.0), "Bravo": (34.0, -118.0), "Charlie": (41.9, -87.6),
    "Delta": (29.8, -95.4), "Echo": (33.7, -84.4), "Foxtrot": (39.7, -105.0),
    "Golf": (47.6, -122.3), "Hotel": (25.8, -80.2),
}
RPM = {"Dry Van": 2.0, "Flatbed": 2.2, "Reefer": 2.3}
TRUE_SLOPE = 0.0002  # log-rate per day


def make_loads(n: int, start: str, end: str, seed: int = 0, prefix: str = "TR", labelled: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(CITIES)
    pu = rng.choice(names, n)
    de = np.array([rng.choice([c for c in names if c != p]) for p in pu])
    dates = pd.to_datetime(rng.choice(pd.date_range(start, end).to_numpy(), n))
    lat1, lon1 = np.array([CITIES[c] for c in pu]).T
    lat2, lon2 = np.array([CITIES[c] for c in de]).T
    from freight_rate.features import haversine_miles

    dist = np.round(haversine_miles(lat1, lon1, lat2, lon2) * 1.18, 1)
    equip = rng.choice(list(RPM), n)
    t = (dates - pd.Timestamp("2025-01-01")).days.to_numpy()
    mi = 1.0 + 0.2 * np.sin(2 * np.pi * t / 365) + rng.normal(0, 0.02, n)
    df = pd.DataFrame({
        "load_id": [f"{prefix}-{i:06d}" for i in range(1, n + 1)],
        "pickup": pu, "delivery": de,
        "pickup_lat": lat1, "pickup_lon": lon1, "delivery_lat": lat2, "delivery_lon": lon2,
        "distance": dist, "equipment": equip,
        "weight": rng.uniform(10_000, 45_000, n).round(), "date": dates,
        "market_index": mi, "quote_signal": rng.normal(2.0, 0.2, n),
    })
    if labelled:
        rpm = np.array([RPM[e] for e in equip]) * mi**0.6 * np.exp(TRUE_SLOPE * t)
        df["posted_rate"] = np.round(dist * rpm * rng.lognormal(0, 0.02, n), 2)
    return df


@pytest.fixture(scope="session")
def train_df() -> pd.DataFrame:
    return make_loads(4000, "2025-01-01", "2025-10-31", seed=1)


@pytest.fixture(scope="session")
def valid_df() -> pd.DataFrame:
    return make_loads(600, "2025-11-01", "2025-12-31", seed=2, prefix="TE", labelled=False)


@pytest.fixture(scope="session")
def market(train_df, valid_df):
    from freight_rate.features import MarketCalendar

    return MarketCalendar.from_frames(train_df, valid_df)
