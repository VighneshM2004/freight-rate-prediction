"""Data loading with explicit schema validation. Fails fast on malformed inputs."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config as C


class SchemaError(ValueError):
    """Raised when an input file does not match its expected schema."""


def _check_columns(df: pd.DataFrame, expected: list[str], label: str) -> None:
    if list(df.columns) != expected:
        raise SchemaError(f"{label}: expected columns {expected}, got {list(df.columns)}")


def _parse_dates(df: pd.DataFrame, label: str) -> pd.DataFrame:
    df = df.copy()
    df[C.DATE_COL] = pd.to_datetime(df[C.DATE_COL], errors="coerce")
    if df[C.DATE_COL].isna().any():
        raise SchemaError(f"{label}: {df[C.DATE_COL].isna().sum()} unparseable dates")
    return df


def _check_common(df: pd.DataFrame, label: str) -> None:
    unknown = set(df["equipment"].dropna()) - set(C.EQUIPMENT_TYPES)
    if unknown:
        raise SchemaError(f"{label}: unknown equipment types {sorted(unknown)}")
    if (df["distance"] <= 0).any() or df["distance"].isna().any():
        raise SchemaError(f"{label}: distance must be positive and non-null")


def load_train(path: Path = C.TRAIN_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    _check_columns(df, C.TRAIN_COLUMNS, "train")
    df = _parse_dates(df, "train")
    _check_common(df, "train")
    if df[C.ID_COL].duplicated().any():
        raise SchemaError("train: duplicate load_id")
    if df[C.TARGET].isna().any() or (df[C.TARGET] <= 0).any():
        raise SchemaError("train: target must be positive and non-null")
    return df


def load_validation(path: Path = C.VALIDATION_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    _check_columns(df, C.VALIDATION_COLUMNS, "validation")
    df = _parse_dates(df, "validation")
    _check_common(df, "validation")
    if df[C.ID_COL].duplicated().any():
        raise SchemaError("validation: duplicate load_id")
    return df


def load_template(path: Path = C.TEMPLATE_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    _check_columns(df, [C.ID_COL, "predicted_rate"], "template")
    return df


def load_december(path: Path = C.DECEMBER_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    _check_columns(df, C.DECEMBER_COLUMNS, "december")
    return _parse_dates(df, "december")
