"""Loading and schema validation for the assessment CSVs."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "load_id", "pickup", "delivery", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "equipment", "weight", "date", "market_index", "quote_signal",
]
TARGET = "posted_rate"
DECEMBER_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
EQUIPMENT = {"Dry Van", "Reefer", "Flatbed"}


class DataError(ValueError):
    pass


def _read(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise DataError(f"file not found: {path}")
    return pd.read_csv(path)


def _parse_dates(df: pd.DataFrame, label: str) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    if df["date"].isna().any():
        raise DataError(f"{label}: {int(df['date'].isna().sum())} unparseable dates")
    return df


def _check_common(df: pd.DataFrame, label: str) -> None:
    if (pd.to_numeric(df["distance"], errors="coerce") <= 0).any() or df["distance"].isna().any():
        raise DataError(f"{label}: distance must be present and positive")
    unknown = set(df["equipment"].dropna()) - EQUIPMENT
    if unknown or df["equipment"].isna().any():
        raise DataError(f"{label}: unexpected equipment values {sorted(unknown)}")
    if df["pickup"].isna().any() or df["delivery"].isna().any():
        raise DataError(f"{label}: missing pickup/delivery city")


def load_labeled(path: Path) -> pd.DataFrame:
    df = _read(path)
    expected = FEATURE_COLUMNS + [TARGET]
    if list(df.columns) != expected:
        raise DataError(f"labeled data columns {list(df.columns)} != {expected}")
    if not df["load_id"].is_unique:
        raise DataError("labeled data: duplicate load_id")
    y = pd.to_numeric(df[TARGET], errors="coerce")
    if y.isna().any() or not np.isfinite(y).all() or (y <= 0).any():
        raise DataError("labeled data: posted_rate must be finite and positive")
    _check_common(df, "labeled data")
    return _parse_dates(df, "labeled data").sort_values(["date", "load_id"], kind="mergesort").reset_index(drop=True)


def load_unlabeled(path: Path) -> pd.DataFrame:
    df = _read(path)
    if TARGET in df.columns:
        raise DataError("final validation file unexpectedly contains posted_rate")
    if list(df.columns) != FEATURE_COLUMNS:
        raise DataError(f"validation columns {list(df.columns)} != {FEATURE_COLUMNS}")
    if not df["load_id"].is_unique:
        raise DataError("validation: duplicate load_id")
    _check_common(df, "validation")
    return _parse_dates(df, "validation")


def load_template(path: Path) -> pd.DataFrame:
    df = _read(path)
    if list(df.columns) != ["load_id", "predicted_rate"]:
        raise DataError("template must have columns load_id,predicted_rate")
    if not df["load_id"].is_unique:
        raise DataError("template: duplicate load_id")
    return df


def load_december(path: Path) -> pd.DataFrame:
    df = _read(path)
    if list(df.columns) != DECEMBER_COLUMNS:
        raise DataError(f"December columns {list(df.columns)} != {DECEMBER_COLUMNS}")
    _check_common(df, "December inputs")
    out = _parse_dates(df, "December inputs")
    if len(out) != 31 or out["date"].duplicated().any():
        raise DataError("December inputs must have 31 unique dates")
    return out
