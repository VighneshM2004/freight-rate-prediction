"""Command-line entry point.

    freight-rate evaluate   # run validation suite -> reports/metrics.json
    freight-rate train      # fit final model on all cleaned data -> artifacts/model.pkl
    freight-rate predict    # write validation_predictions.csv and December inputs
    freight-rate all        # evaluate + train + predict
"""
from __future__ import annotations

import argparse
import json
import logging
import time

from . import config as C
from .cleaning import LabelOutlierFilter
from .evaluate import run_evaluation, tune_n_estimators
from .features import MarketCalendar
from .io import load_december, load_template, load_train, load_validation
from .models import RateModel
from .predict import city_coordinates, predict_december, predict_validation

log = logging.getLogger("freight_rate")
MODEL_PATH = C.ARTIFACTS_DIR / "model.pkl"
# Final fit sees ~25% more rows than the tuning fit (Jan-Oct vs Jan-Jul+Aug); scale trees modestly.
FINAL_TREE_SCALE = 1.15


def _load():
    train, validation = load_train(), load_validation()
    market = MarketCalendar.from_frames(train, validation)
    return train, validation, market


def cmd_evaluate() -> dict:
    train, _, market = _load()
    t0 = time.time()
    results = run_evaluation(train, market)
    C.REPORTS_DIR.mkdir(exist_ok=True)
    (C.REPORTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    h = results["temporal_holdout"]
    log.info(
        "Holdout Sep-Oct  model MAE=$%.2f MAPE=%.2f%% | baseline MAE=$%.2f MAPE=%.2f%%  (%.0fs)",
        h["model"]["mae"], h["model"]["mape"], h["baseline"]["mae"], h["baseline"]["mape"], time.time() - t0,
    )
    return results


def cmd_train() -> RateModel:
    train, _, market = _load()
    n_est = int(round(tune_n_estimators(train, market) * FINAL_TREE_SCALE))
    filt = LabelOutlierFilter().fit(train)
    mask = filt.is_outlier(train)
    model = RateModel().fit(train.loc[~mask], market, n_estimators=n_est)
    model.save(MODEL_PATH)
    C.REPORTS_DIR.mkdir(exist_ok=True)
    model.feature_importance().rename("gain").to_csv(C.REPORTS_DIR / "feature_importance.csv", index_label="feature")
    summary = model.describe() | {"rows_trained": int((~mask).sum()), "label_outliers_removed": int(mask.sum())}
    (C.REPORTS_DIR / "model_card.json").write_text(json.dumps(summary, indent=2))
    log.info("Trained on %d rows (%d outliers removed), %d trees -> %s", (~mask).sum(), mask.sum(), n_est, MODEL_PATH)
    return model


def cmd_predict() -> None:
    train, validation, market = _load()
    model = RateModel.load(MODEL_PATH)
    preds = predict_validation(model, validation, load_template(), market)
    preds.to_csv(C.PREDICTIONS_PATH, index=False)
    dec = predict_december(model, load_december(), city_coordinates(train, validation), market)
    dec.to_csv(C.DECEMBER_PATH, index=False)  # README: fill this file in place
    log.info("Wrote %s (%d rows) and %s", C.PREDICTIONS_PATH.name, len(preds), C.DECEMBER_PATH.name)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="freight-rate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["evaluate", "train", "predict", "all"])
    args = parser.parse_args(argv)
    if args.command in ("evaluate", "all"):
        cmd_evaluate()
    if args.command in ("train", "all"):
        cmd_train()
    if args.command in ("predict", "all"):
        cmd_predict()


if __name__ == "__main__":
    main()
