"""Data-quality handling.

Two separate concerns:
  * Feature cleaning  - applied identically to train, validation and December inputs.
  * Label cleaning    - train only; identifies corrupted posted_rate values.

Every correction leaves an indicator column so the model (and reviewers) can see it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C


def clean_features(df: pd.DataFrame, cfg: C.CleaningConfig = C.CLEANING) -> pd.DataFrame:
    """Fix feature-level quality issues. Pure function: returns a new frame."""
    out = df.copy()

    weight = out["weight"]
    out["weight_was_negative"] = (weight < 0).astype(np.int8)
    # Negative weights are sign errors: their rate-per-mile matches typical ~30k lb loads.
    out["weight"] = weight.abs()
    out["weight_is_capped"] = np.isclose(out["weight"], cfg.weight_cap).astype(np.int8)
    out["weight_was_missing"] = out["weight"].isna().astype(np.int8)

    if "market_index" in out:
        out["market_index_was_missing"] = out["market_index"].isna().astype(np.int8)
    return out


def distance_band(distance: pd.Series, cfg: C.CleaningConfig = C.CLEANING) -> pd.Series:
    return pd.cut(distance, bins=list(cfg.distance_bands), right=True, labels=False).astype(int)


@dataclass
class LabelOutlierFilter:
    """Flags rows whose rate-per-mile is implausible relative to comparable loads.

    Reference = median rate-per-mile per (equipment, distance band), fitted on training rows
    only so the rule never sees held-out labels.
    """

    cfg: C.CleaningConfig = C.CLEANING
    reference_: pd.Series | None = None

    def fit(self, df: pd.DataFrame) -> "LabelOutlierFilter":
        rpm = df[C.TARGET] / df["distance"]
        keys = [df["equipment"], distance_band(df["distance"], self.cfg)]
        self.reference_ = rpm.groupby(keys).median()
        return self

    def ratio(self, df: pd.DataFrame) -> pd.Series:
        if self.reference_ is None:
            raise RuntimeError("LabelOutlierFilter must be fitted first")
        idx = pd.MultiIndex.from_arrays([df["equipment"], distance_band(df["distance"], self.cfg)])
        ref = self.reference_.reindex(idx).to_numpy()
        return pd.Series((df[C.TARGET] / df["distance"]).to_numpy() / ref, index=df.index)

    def is_outlier(self, df: pd.DataFrame) -> pd.Series:
        r = self.ratio(df)
        return (r < self.cfg.outlier_ratio_low) | (r > self.cfg.outlier_ratio_high)
