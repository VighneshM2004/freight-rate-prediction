"""Validation strategy.

The final predictions are a 2-month forward forecast (train ends 2025-10-31, validation is
Nov-Dec) that also includes 8 cities never seen in training. The splits mirror both shifts:

  1. Temporal holdout   : fit Jan-Aug, test Sep-Oct (same 2-month horizon). Headline metric.
                          Number of trees chosen by early stopping on Aug while fitting Jan-Jul,
                          so the test months never influence any choice.
  2. Rolling-origin CV  : 4 expanding-window folds, each testing the next 2 months.
                          Measures stability across the season.
  3. Unseen-city test   : as (1), but chosen cities are removed from training and the test
                          set contains only loads touching them. Simulates the 12% of
                          validation rows with unseen cities.

All label cleaning is fitted on each fold's training rows only. Metrics are reported on the
clean test rows (primary) and on all test rows (incl. corrupted labels) for transparency.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C
from .cleaning import LabelOutlierFilter, distance_band
from .features import MarketCalendar
from .models import BaselineModel, RateModel


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    ss_res, ss_tot = np.sum(err**2), np.sum((y_true - y_true.mean()) ** 2)
    return {
        "n": int(len(y_true)),
        "mae": float(np.mean(np.abs(err))),
        "mape": float(np.mean(np.abs(err) / y_true) * 100),
        "median_ape": float(np.median(np.abs(err) / y_true) * 100),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "r2": float(1 - ss_res / ss_tot),
    }


def month_range(df: pd.DataFrame, start: int, end: int) -> pd.Series:
    m = df[C.DATE_COL].dt.month
    return (m >= start) & (m <= end)


@dataclass
class FoldResult:
    name: str
    model: dict
    baseline: dict
    model_all_rows: dict
    baseline_all_rows: dict


def _clean(train: pd.DataFrame) -> tuple[pd.DataFrame, LabelOutlierFilter]:
    filt = LabelOutlierFilter().fit(train)
    return train.loc[~filt.is_outlier(train)], filt


def tune_n_estimators(
    df: pd.DataFrame, market: MarketCalendar, params: C.ModelConfig = C.MODEL, fit_months=(1, 7), stop_months=(8, 8)
) -> int:
    """Early-stop on a later month to pick tree count; returns best iteration."""
    fit = df[month_range(df, *fit_months)]
    stop = df[month_range(df, *stop_months)]
    fit_clean, filt = _clean(fit)
    stop_clean = stop.loc[~filt.is_outlier(stop)]
    model = RateModel(params=params).fit(fit_clean, market, eval_df=stop_clean)
    return model.best_iteration_


def run_fold(name, train, test, market, n_estimators, params: C.ModelConfig = C.MODEL) -> tuple[FoldResult, np.ndarray, pd.Series]:
    train_clean, filt = _clean(train)
    test_ok = ~filt.is_outlier(test)

    model = RateModel(params=params).fit(train_clean, market, n_estimators=n_estimators)
    base = BaselineModel().fit(train_clean)
    p_model, p_base = model.predict(test, market), base.predict(test)
    y = test[C.TARGET].to_numpy()
    ok = test_ok.to_numpy()

    res = FoldResult(
        name=name,
        model=metrics(y[ok], p_model[ok]),
        baseline=metrics(y[ok], p_base[ok]),
        model_all_rows=metrics(y, p_model),
        baseline_all_rows=metrics(y, p_base),
    )
    return res, p_model, test_ok


def breakdown(test: pd.DataFrame, pred: np.ndarray, ok: pd.Series) -> dict:
    t = test.loc[ok].assign(pred=pred[ok.to_numpy()])
    out = {}
    for key, grouper in {"equipment": t["equipment"], "distance_band": distance_band(t["distance"])}.items():
        out[key] = {
            str(k): metrics(g[C.TARGET], g["pred"]) for k, g in t.groupby(grouper)
        }
    return out


def run_evaluation(df: pd.DataFrame, market: MarketCalendar, params: C.ModelConfig = C.MODEL, seed: int = C.SEED) -> dict:
    n_est = tune_n_estimators(df, market, params)
    results: dict = {"n_estimators_tuned": n_est}

    # 1. Temporal holdout
    train, test = df[month_range(df, 1, 8)], df[month_range(df, 9, 10)]
    hold, pred, ok = run_fold("holdout_sep_oct", train, test, market, n_est, params)
    results["temporal_holdout"] = hold.__dict__
    results["holdout_breakdown"] = breakdown(test, pred, ok)

    # 2. Rolling-origin CV (expanding window, 2-month test)
    folds = []
    for end in (5, 6, 7, 8):
        tr, te = df[month_range(df, 1, end)], df[month_range(df, end + 1, end + 2)]
        r, _, _ = run_fold(f"train_1-{end}_test_{end + 1}-{end + 2}", tr, te, market, n_est, params)
        folds.append(r.__dict__)
    results["rolling_cv"] = folds
    results["rolling_cv_summary"] = {
        k: {
            m: float(np.mean([f[k][m] for f in folds]))
            for m in ("mae", "mape", "rmse", "r2")
        } | {"mape_std": float(np.std([f[k]["mape"] for f in folds]))}
        for k in ("model", "baseline")
    }

    # 3. Unseen-city simulation (3 repeats, 8 cities each - matching validation)
    rng = np.random.default_rng(seed)
    cities = np.array(sorted(set(df["pickup"]) | set(df["delivery"])))
    city_folds = []
    for i in range(3):
        held = set(rng.choice(cities, size=8, replace=False))
        touches = df["pickup"].isin(held) | df["delivery"].isin(held)
        tr = df[month_range(df, 1, 8) & ~touches]
        te = df[month_range(df, 9, 10) & touches]
        r, _, _ = run_fold(f"unseen_cities_{i}", tr, te, market, n_est, params)
        d = r.__dict__ | {"held_out_cities": sorted(held)}
        city_folds.append(d)
    results["unseen_city"] = city_folds
    results["unseen_city_summary"] = {
        k: {m: float(np.mean([f[k][m] for f in city_folds])) for m in ("mae", "mape", "r2")}
        for k in ("model", "baseline")
    }
    return results
