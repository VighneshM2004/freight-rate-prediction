"""Models: a transparent baseline and the production LightGBM model.

Both are fitted on label-cleaned rows only. The LightGBM model predicts log(rate):
rates span 57-25k dollars and errors are multiplicative (rate ~ distance x rate-per-mile).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field, asdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config as C
from .cleaning import distance_band
from .features import CATEGORICAL_FEATURES, FeatureBuilder, MarketCalendar


@dataclass
class BaselineModel:
    """rate = distance x median rate-per-mile for (equipment, distance band)."""

    reference_: pd.Series | None = None
    global_: float | None = None

    def fit(self, df: pd.DataFrame, market: MarketCalendar | None = None) -> "BaselineModel":
        rpm = df[C.TARGET] / df["distance"]
        self.reference_ = rpm.groupby([df["equipment"], distance_band(df["distance"])]).median()
        self.global_ = float(rpm.median())
        return self

    def predict(self, df: pd.DataFrame, market: MarketCalendar | None = None) -> np.ndarray:
        idx = pd.MultiIndex.from_arrays([df["equipment"], distance_band(df["distance"])])
        rpm = self.reference_.reindex(idx).fillna(self.global_).to_numpy()
        return df["distance"].to_numpy() * rpm


def days_elapsed(dates: pd.Series) -> np.ndarray:
    return ((dates - pd.Timestamp(C.TREND_ORIGIN)).dt.days).to_numpy(dtype=float)


@dataclass
class LinearTimeTrend:
    """Slope (log-rate per day) of the drift not explained by lane/equipment or market_index.

    Estimated by OLS on daily means of log(rate / baseline) against [1, market_index, day].
    Daily aggregation gives one point per day, so busy days do not dominate and row-level
    noise averages out. Controlling for market_index keeps seasonality out of the slope.
    """

    slope_: float = 0.0

    def fit(self, df: pd.DataFrame) -> "LinearTimeTrend":
        base = BaselineModel().fit(df)
        rel = np.log(df[C.TARGET].to_numpy() / base.predict(df))
        daily = (
            pd.DataFrame({"rel": rel, "mi": df["market_index"].to_numpy(), "t": days_elapsed(df[C.DATE_COL])})
            .groupby("t").mean().dropna().reset_index()
        )
        x = np.c_[np.ones(len(daily)), daily["mi"], daily["t"]]
        self.slope_ = float(np.linalg.lstsq(x, daily["rel"].to_numpy(), rcond=None)[0][2])
        return self

    def offset(self, dates: pd.Series) -> np.ndarray:
        return self.slope_ * days_elapsed(dates)


@dataclass
class RateModel:
    """FeatureBuilder + LightGBM regressor on log(posted_rate)."""

    params: C.ModelConfig = field(default_factory=lambda: C.MODEL)
    features: FeatureBuilder = field(default_factory=FeatureBuilder)
    trend: LinearTimeTrend = field(default_factory=LinearTimeTrend)
    booster_: lgb.LGBMRegressor | None = None
    best_iteration_: int | None = None

    def _offset(self, df: pd.DataFrame) -> np.ndarray:
        return self.trend.offset(df[C.DATE_COL]) if self.params.trend == "linear" else np.zeros(len(df))

    def _estimator(self, n_estimators: int) -> lgb.LGBMRegressor:
        p = self.params
        return lgb.LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=p.learning_rate,
            num_leaves=p.num_leaves,
            min_child_samples=p.min_child_samples,
            subsample=p.subsample,
            subsample_freq=p.subsample_freq,
            colsample_bytree=p.colsample_bytree,
            reg_lambda=p.reg_lambda,
            objective=p.objective,
            **({"alpha": p.huber_alpha} if p.objective == "huber" else {}),
            random_state=C.SEED,
            n_jobs=-1,
            verbose=-1,
            **p.extra,
        )

    def fit(
        self,
        df: pd.DataFrame,
        market: MarketCalendar,
        eval_df: pd.DataFrame | None = None,
        n_estimators: int | None = None,
    ) -> "RateModel":
        """Fit. With eval_df, early-stops on it; otherwise uses n_estimators (or config max)."""
        self.features.fit(df)
        if self.params.trend == "linear":
            self.trend.fit(df)
        x = self.features.transform(df, market)
        y = np.log(df[C.TARGET].to_numpy()) - self._offset(df)

        if eval_df is not None:
            est = self._estimator(self.params.n_estimators)
            xe = self.features.transform(eval_df, market)
            ye = np.log(eval_df[C.TARGET].to_numpy()) - self._offset(eval_df)
            est.fit(
                x, y,
                eval_set=[(xe, ye)],
                eval_metric="l1",
                categorical_feature=CATEGORICAL_FEATURES,
                callbacks=[lgb.early_stopping(self.params.early_stopping_rounds, verbose=False)],
            )
            self.best_iteration_ = int(est.best_iteration_)
        else:
            est = self._estimator(n_estimators or self.params.n_estimators)
            est.fit(x, y, categorical_feature=CATEGORICAL_FEATURES)
            self.best_iteration_ = est.n_estimators
        self.booster_ = est
        return self

    def predict(self, df: pd.DataFrame, market: MarketCalendar) -> np.ndarray:
        if self.booster_ is None:
            raise RuntimeError("RateModel must be fitted first")
        x = self.features.transform(df, market)
        return np.exp(self.booster_.predict(x, num_iteration=self.best_iteration_) + self._offset(df))

    def feature_importance(self) -> pd.Series:
        b = self.booster_.booster_
        return pd.Series(b.feature_importance("gain"), index=b.feature_name()).sort_values(ascending=False)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: Path) -> "RateModel":
        with open(path, "rb") as fh:
            return pickle.load(fh)

    def describe(self) -> dict:
        return {
            "params": asdict(self.params),
            "best_iteration": self.best_iteration_,
            "trend_slope_per_day": self.trend.slope_,
            "trend_pct_per_30_days": float(np.expm1(self.trend.slope_ * 30) * 100),
        }
