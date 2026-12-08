"""Chronological fold definitions (complete dates are atomic)."""
from __future__ import annotations

import pandas as pd

FOLDS = {
    "dev_fold1": ("2025-04-30", "2025-05-01", "2025-06-30"),
    "dev_fold2": ("2025-06-30", "2025-07-01", "2025-08-31"),
    "locked_check": ("2025-08-31", "2025-09-01", "2025-10-31"),
}
DEV_FOLDS = ["dev_fold1", "dev_fold2"]


def split(df: pd.DataFrame, fold: str):
    train_end, eval_start, eval_end = map(pd.Timestamp, FOLDS[fold])
    tr = df[df["date"] <= train_end]
    ev = df[(df["date"] >= eval_start) & (df["date"] <= eval_end)]
    assert tr["date"].max() < ev["date"].min()
    return tr, ev
