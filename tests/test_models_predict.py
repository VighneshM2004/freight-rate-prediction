from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from freight_rate import config as C
from freight_rate.evaluate import metrics
from freight_rate.io import SchemaError, load_train
from freight_rate.models import BaselineModel, LinearTimeTrend, RateModel
from freight_rate.predict import build_december_features, city_coordinates, predict_december, predict_validation

from .conftest import TRUE_SLOPE

FAST = replace(C.MODEL, n_estimators=150)


@pytest.fixture(scope="module")
def model(train_df, market):
    return RateModel(params=FAST).fit(train_df, market, n_estimators=150)


def test_metrics_perfect_prediction():
    m = metrics([100, 200], [100, 200])
    assert m["mae"] == 0 and m["mape"] == 0 and m["r2"] == 1


def test_trend_recovers_known_slope(train_df):
    assert LinearTimeTrend().fit(train_df).slope_ == pytest.approx(TRUE_SLOPE, rel=0.25)


def test_model_beats_baseline_on_future_period(train_df, market):
    fit, test = train_df[train_df.date.dt.month <= 8], train_df[train_df.date.dt.month > 8]
    m = RateModel(params=FAST).fit(fit, market, n_estimators=150)
    b = BaselineModel().fit(fit)
    assert metrics(test.posted_rate, m.predict(test, market))["mape"] < metrics(test.posted_rate, b.predict(test))["mape"]


def test_predictions_positive_and_finite(model, valid_df, market):
    p = model.predict(valid_df, market)
    assert np.isfinite(p).all() and (p > 0).all()


def test_save_load_roundtrip(model, valid_df, market, tmp_path):
    path = tmp_path / "m.pkl"
    model.save(path)
    np.testing.assert_allclose(RateModel.load(path).predict(valid_df, market), model.predict(valid_df, market))


def test_validation_output_matches_template_order(model, valid_df, market):
    template = valid_df[["load_id"]].sample(frac=1, random_state=0).assign(predicted_rate=np.nan)
    out = predict_validation(model, valid_df, template, market)
    assert list(out.columns) == ["load_id", "predicted_rate"]
    assert out["load_id"].tolist() == template["load_id"].tolist()
    assert (out["predicted_rate"] > 0).all()


def test_validation_output_rejects_unknown_ids(model, valid_df, market):
    template = pd.DataFrame({"load_id": ["TE-999999"], "predicted_rate": [np.nan]})
    with pytest.raises(ValueError):
        predict_validation(model, valid_df, template, market)


def _december(pickup="Alpha", delivery="Charlie"):
    dates = pd.date_range("2025-12-01", "2025-12-31")
    return pd.DataFrame({
        "pickup": pickup, "delivery": delivery, "distance": 800.0, "equipment": "Dry Van",
        "weight": 32_000.0, "date": dates, "predicted_rate": np.nan,
    })


def test_december_predictions_schema(model, train_df, valid_df, market):
    out = predict_december(model, _december(), city_coordinates(train_df, valid_df), market)
    assert list(out.columns) == C.DECEMBER_COLUMNS and len(out) == 31
    assert (out["predicted_rate"] > 0).all()


def test_december_unknown_city_fails_loudly(train_df, valid_df, market):
    with pytest.raises(ValueError, match="no coordinates"):
        build_december_features(_december(pickup="Atlantis"), city_coordinates(train_df, valid_df), market)


def test_schema_error_on_wrong_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1]}).to_csv(bad, index=False)
    with pytest.raises(SchemaError):
        load_train(bad)
