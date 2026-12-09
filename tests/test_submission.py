"""Integration checks on the real submission files. Skipped when the data is not present."""
import importlib.util

import pandas as pd
import pytest

from freight_rate import config as C

pytestmark = pytest.mark.skipif(
    not (C.PREDICTIONS_PATH.exists() and (C.ROOT / "score.py").exists()),
    reason="run `make all` with the assessment data first",
)


@pytest.fixture(scope="module")
def scorer():
    spec = importlib.util.spec_from_file_location("score", C.ROOT / "score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_validation_predictions_pass_official_checks(scorer):
    scorer.validate_predictions(pd.read_csv(C.PREDICTIONS_PATH))


def test_december_predictions_pass_official_checks(scorer):
    scorer.validate_december(pd.read_csv(C.DECEMBER_PATH))


def test_predictions_in_plausible_range():
    preds = pd.read_csv(C.PREDICTIONS_PATH).set_index("load_id")["predicted_rate"]
    val = pd.read_csv(C.VALIDATION_PATH).set_index("load_id")
    rpm = preds / val.loc[preds.index, "distance"]
    assert rpm.between(1.0, 5.0).all()
