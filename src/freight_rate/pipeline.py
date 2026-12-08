"""Final model: an equal-weight blend of two CatBoost rate-per-mile models that
differ only in how they set the market level for future dates.

  * market component : level = Huber fit of log(rate/mile) on the daily market index,
                       plus a 56-day recent-level anchor
  * persistence comp.: no market index; level = 56-day recent-level anchor only

Both use the same chart-capable feature contract (features.py). The 50/50 weight
hedges an unstable market-index sensitivity: it was best on May-Aug and worst on
Sep-Oct (see report). It was chosen after the locked check, so it is disclosed as
an exploratory, post-holdout decision.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import (DECEMBER_COLUMNS, DataError, load_december, load_labeled, load_template,
                   load_unlabeled)
from .models import BoostedRate, gross_outlier_mask, market_table

SEED = 42
BLEND_WEIGHT_MARKET = 0.5
PARAMS = dict(iterations=1500, learning_rate=0.06, depth=6, l2_leaf_reg=3)


def make_components(seed: int = SEED):
    common = dict(lib="catboost", target="log_rpm", train_filter=gross_outlier_mask,
                  anchor_days=56, drop=("lane",), params=PARAMS, seed=seed)
    return {
        "market": BoostedRate(level="mi", name="market", **common),
        "persistence": BoostedRate(level=None, name="persistence", **common),
    }


class FinalModel:
    def __init__(self, seed: int = SEED, weight_market: float = BLEND_WEIGHT_MARKET):
        self.seed = seed
        self.w = weight_market
        self.components = make_components(seed)

    def fit(self, train: pd.DataFrame, table: dict) -> "FinalModel":
        for m in self.components.values():
            m.fit(train, market_table=table)
        self.table = table
        self.train_end = str(train["date"].max().date())
        return self

    def predict(self, df: pd.DataFrame, table: dict | None = None) -> np.ndarray:
        table = table if table is not None else self.table
        pm = self.components["market"].predict(df, market_table=table)
        pp = self.components["persistence"].predict(df, market_table=table)
        return self.w * pm + (1 - self.w) * pp


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def check_predictions(values: np.ndarray, n: int, label: str) -> None:
    values = np.asarray(values, float)
    if len(values) != n:
        raise DataError(f"{label}: expected {n} predictions, got {len(values)}")
    if not np.isfinite(values).all():
        raise DataError(f"{label}: non-finite predictions")
    if (values <= 0).any():
        raise DataError(f"{label}: non-positive predictions")


def train(train_path: Path, validation_path: Path, model_dir: Path) -> dict:
    t0 = time.time()
    train_df = load_labeled(train_path)
    val_df = load_unlabeled(validation_path)
    if set(train_df.load_id) & set(val_df.load_id):
        raise DataError("train and validation load_id overlap")
    # Daily market index table from FEATURES only (train + final-validation rows);
    # this is how the December template, which has no market_index column, gets its level.
    table = market_table(train_df, val_df)
    model = FinalModel().fit(train_df, table)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    with open(model_dir / "model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    import catboost, sklearn
    meta = {
        "trained_rows": len(train_df),
        "train_date_range": [str(train_df.date.min().date()), str(train_df.date.max().date())],
        "blend_weight_market": model.w,
        "anchors": {k: round(m.anchor, 5) for k, m in model.components.items()},
        "market_level_coef": {"intercept": float(model.components["market"].lvl.reg.intercept_),
                              "slope": float(model.components["market"].lvl.reg.coef_[0])},
        "params": PARAMS, "seed": SEED,
        "input_sha256": {"train": sha256(train_path), "validation": sha256(validation_path)},
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                     "catboost": catboost.__version__, "scikit-learn": sklearn.__version__},
        "seconds": round(time.time() - t0, 1),
    }
    (model_dir / "model_meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def load_model(model_dir: Path) -> FinalModel:
    path = Path(model_dir) / "model.pkl"
    if not path.is_file():
        raise DataError(f"model artifact not found: {path} (run `train` first)")
    with open(path, "rb") as fh:
        model = pickle.load(fh)
    if not isinstance(model, FinalModel):
        raise DataError(f"unexpected model artifact type in {path}")
    return model


def predict(model_dir: Path, validation_path: Path, template_path: Path, december_path: Path,
            out_predictions: Path, out_december: Path) -> dict:
    model = load_model(model_dir)
    val_df = load_unlabeled(validation_path)
    template = load_template(template_path)
    if set(template.load_id) != set(val_df.load_id) or len(template) != len(val_df):
        raise DataError("template IDs do not match validation IDs")

    pred = model.predict(val_df)
    check_predictions(pred, len(val_df), "validation")
    by_id = pd.Series(pred, index=val_df["load_id"].to_numpy())
    out = template[["load_id"]].copy()
    out["predicted_rate"] = out["load_id"].map(by_id).round(2).to_numpy()
    check_predictions(out["predicted_rate"].to_numpy(), len(template), "validation export")
    _atomic_write_csv(out, out_predictions)

    dec_raw = pd.read_csv(december_path)
    dec = load_december(december_path)
    dpred = model.predict(dec)
    check_predictions(dpred, 31, "December")
    dec_out = dec_raw.copy()
    dec_out["predicted_rate"] = np.round(dpred, 2)
    if list(dec_out.columns) != DECEMBER_COLUMNS:
        raise DataError("December column order changed")
    unchanged = dec_out.drop(columns="predicted_rate").astype(str).equals(dec_raw.drop(columns="predicted_rate").astype(str))
    if not unchanged:
        raise DataError("December fixed inputs were modified")
    _atomic_write_csv(dec_out, out_december)
    return {
        "validation_rows": len(out),
        "validation_pred_summary": out["predicted_rate"].describe().round(2).to_dict(),
        "positivity_floor_hits": int((pred <= 1.0).sum()),
        "december_min_max": [float(dec_out.predicted_rate.min()), float(dec_out.predicted_rate.max())],
    }
