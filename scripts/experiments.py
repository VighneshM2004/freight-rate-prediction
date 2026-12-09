"""Model-selection experiments. Compares variants on the rolling-origin CV and Sep-Oct holdout.

    python scripts/experiments.py   -> reports/experiments.csv
"""
from __future__ import annotations

from dataclasses import replace

import pandas as pd

from freight_rate import config as C
from freight_rate import evaluate as E
from freight_rate.features import MarketCalendar
from freight_rate.io import load_train, load_validation

VARIANTS = {
    "lgbm_huber_no_trend": replace(C.MODEL, trend="none", objective="huber"),
    "lgbm_l2_no_trend": replace(C.MODEL, trend="none", objective="regression"),
    "lgbm_huber_linear_trend": replace(C.MODEL, trend="linear", objective="huber"),
    "lgbm_l2_linear_trend (selected)": replace(C.MODEL, trend="linear", objective="regression"),
}


def run() -> pd.DataFrame:
    train = load_train()
    market = MarketCalendar.from_frames(train, load_validation())
    rows = []
    for name, params in VARIANTS.items():
        n_est = E.tune_n_estimators(train, market, params)
        hold, _, _ = E.run_fold("holdout", train[E.month_range(train, 1, 8)], train[E.month_range(train, 9, 10)], market, n_est, params)
        cv = [
            E.run_fold("cv", train[E.month_range(train, 1, e)], train[E.month_range(train, e + 1, e + 2)], market, n_est, params)[0]
            for e in (5, 6, 7, 8)
        ]
        rows.append({
            "variant": name, "trees": n_est,
            "holdout_mae": hold.model["mae"], "holdout_mape": hold.model["mape"],
            "cv_mae": sum(f.model["mae"] for f in cv) / 4, "cv_mape": sum(f.model["mape"] for f in cv) / 4,
            "cv_mape_worst": max(f.model["mape"] for f in cv),
        })
        if name == "lgbm_huber_no_trend":
            rows.append({
                "variant": "baseline_rpm_table", "trees": 0,
                "holdout_mae": hold.baseline["mae"], "holdout_mape": hold.baseline["mape"],
                "cv_mae": sum(f.baseline["mae"] for f in cv) / 4, "cv_mape": sum(f.baseline["mape"] for f in cv) / 4,
                "cv_mape_worst": max(f.baseline["mape"] for f in cv),
            })
    df = pd.DataFrame(rows).round(3)
    C.REPORTS_DIR.mkdir(exist_ok=True)
    df.to_csv(C.REPORTS_DIR / "experiments.csv", index=False)
    return df


if __name__ == "__main__":
    print(run().to_string(index=False))
