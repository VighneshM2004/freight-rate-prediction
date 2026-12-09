"""Central configuration: paths, schema, and every tunable constant in one place."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"

TREND_ORIGIN = "2025-01-01"  # day 0 for the time trend

TRAIN_PATH = DATA_DIR / "train_test.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"
PREDICTIONS_PATH = ROOT / "validation_predictions.csv"

TARGET = "posted_rate"
ID_COL = "load_id"
DATE_COL = "date"

FEATURE_COLUMNS = [
    "pickup", "delivery", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "equipment", "weight", "date", "market_index", "quote_signal",
]
TRAIN_COLUMNS = [ID_COL, *FEATURE_COLUMNS, TARGET]
VALIDATION_COLUMNS = [ID_COL, *FEATURE_COLUMNS]
DECEMBER_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]

EQUIPMENT_TYPES = ("Dry Van", "Flatbed", "Reefer")

SEED = 42


@dataclass(frozen=True)
class CleaningConfig:
    # Observed hard ceiling on weight (1.2k train rows sit exactly here) -> treated as censored.
    weight_cap: float = 47_500.0
    # Label-outlier rule: rate-per-mile vs. the equipment x distance-band median.
    # The empirical ratio distribution is bimodal with an empty gap between ~0.47 and ~2.0,
    # so these bounds separate corrupted labels without touching genuine variation.
    outlier_ratio_low: float = 0.5
    outlier_ratio_high: float = 2.0
    distance_bands: tuple[float, ...] = (0, 150, 300, 500, 800, 1200, 2000, float("inf"))


@dataclass(frozen=True)
class ModelConfig:
    n_estimators: int = 2000
    learning_rate: float = 0.03
    num_leaves: int = 63
    min_child_samples: int = 40
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0
    early_stopping_rounds: int = 100
    # L2 on log-rate after label cleaning. Huber was compared (reports/experiments.csv):
    # equal holdout error, worse rolling-CV MAE, ~2x the trees.
    objective: str = "regression"
    huber_alpha: float = 0.15  # used only when objective == "huber"
    # Rates drift upward independently of market_index (~+0.6%/month in Jan-Oct). Trees cannot
    # extrapolate, so a linear log-rate trend is estimated on training rows, removed from the
    # target, and re-applied at prediction time. "none" disables it (ablation).
    trend: str = "linear"
    extra: dict = field(default_factory=dict)


CLEANING = CleaningConfig()
MODEL = ModelConfig()
