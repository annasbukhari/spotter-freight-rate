from __future__ import annotations

import numpy as np


def regression_report(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    err = y_pred - y_true
    ae = np.abs(err)
    return {
        "n": int(len(y_true)),
        "mae": float(ae.mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "wape": float(ae.sum() / np.abs(y_true).sum()),
        "bias": float(err.mean()),
        "p90_ae": float(np.quantile(ae, 0.9)),
        "median_ape": float(np.median(ae / y_true)),
    }
