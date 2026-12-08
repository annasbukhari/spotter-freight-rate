"""Run named candidates on chronological folds and log metrics + predictions.

usage: python experiments/run.py --folds dev_fold1 dev_fold2 --candidates base cb_core ...
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from freight_rate.data import load_labeled, TARGET
from freight_rate.metrics import regression_report
from freight_rate.models import BoostedRate, market_table, gross_outlier_mask, GlobalMedian, ShrunkRatePerMile
from freight_rate.validation import split

OUT = ROOT / "artifacts" / "experiments"


def candidates():
    return {
        "global_median": lambda: GlobalMedian(),
        "shrunk_rpm": lambda: ShrunkRatePerMile(use_lane=False),
        "shrunk_rpm_lane": lambda: ShrunkRatePerMile(use_lane=True),
        "cb_rpm_mae": lambda: BoostedRate("catboost", "rpm_mae"),
        "cb_log_rpm": lambda: BoostedRate("catboost", "log_rpm"),
        "cb_dollar_mae": lambda: BoostedRate("catboost", "dollar_mae"),
        "cb_rpm_mae_mkt": lambda: BoostedRate("catboost", "rpm_mae", use_market=True),
        "cb_rpm_mae_nogeo": lambda: BoostedRate("catboost", "rpm_mae", drop=("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "straight_line_miles", "circuity"), name="cb_rpm_mae_nogeo"),
        "cb_rpm_mae_nolane": lambda: BoostedRate("catboost", "rpm_mae", drop=("lane",), name="cb_rpm_mae_nolane"),
        "cb_rpm_mae_nodow": lambda: BoostedRate("catboost", "rpm_mae", drop=("dow",), name="cb_rpm_mae_nodow"),
        "cb_rpm_mae_noweight": lambda: BoostedRate("catboost", "rpm_mae", drop=("weight_clean", "weight_missing", "weight_was_negative"), name="cb_rpm_mae_noweight"),
        "cb_daymkt": lambda: BoostedRate("catboost", "rpm_mae", day_market_feature=True, name="cb_daymkt"),
        "cb_lvl_mi": lambda: BoostedRate("catboost", "rpm_mae", level="mi", name="cb_lvl_mi"),
        "cb_lvl_mi_trend": lambda: BoostedRate("catboost", "rpm_mae", level="mi_trend", name="cb_lvl_mi_trend"),
        "cb_lvl_mi_trend_daymkt": lambda: BoostedRate("catboost", "rpm_mae", level="mi_trend", day_market_feature=True, name="cb_lvl_mi_trend_daymkt"),
        "lgb_lvl_mi_trend": lambda: BoostedRate("lightgbm", "rpm_mae", level="mi_trend", name="lgb_lvl_mi_trend"),
        "cb_lvl_mi_clean": lambda: BoostedRate("catboost", "rpm_mae", level="mi", train_filter=gross_outlier_mask, name="cb_lvl_mi_clean"),
        "cb_lvl_mi_clean_log": lambda: BoostedRate("catboost", "log_rpm", level="mi", train_filter=gross_outlier_mask, name="cb_lvl_mi_clean_log"),
        "cb_lvl_mi_clean_d8": lambda: BoostedRate("catboost", "rpm_mae", level="mi", train_filter=gross_outlier_mask, params=dict(depth=8), name="cb_lvl_mi_clean_d8"),
        "cb_lvl_mi_clean_d4": lambda: BoostedRate("catboost", "rpm_mae", level="mi", train_filter=gross_outlier_mask, params=dict(depth=4, iterations=2500), name="cb_lvl_mi_clean_d4"),
        "cb_lvl_mi_clean_lr03": lambda: BoostedRate("catboost", "rpm_mae", level="mi", train_filter=gross_outlier_mask, params=dict(learning_rate=0.03, iterations=3000), name="cb_lvl_mi_clean_lr03"),
        "lgb_lvl_mi_clean": lambda: BoostedRate("lightgbm", "rpm_mae", level="mi", train_filter=gross_outlier_mask, name="lgb_lvl_mi_clean"),
        "cb_lvl_mi_clean_log_a56": lambda: BoostedRate("catboost", "log_rpm", level="mi", train_filter=gross_outlier_mask, anchor_days=56, name="cb_lvl_mi_clean_log_a56"),
        "cb_lvl_mi_clean_log_a28": lambda: BoostedRate("catboost", "log_rpm", level="mi", train_filter=gross_outlier_mask, anchor_days=28, name="cb_lvl_mi_clean_log_a28"),
        "cb_clean_log_a56_nomkt": lambda: BoostedRate("catboost", "log_rpm", train_filter=gross_outlier_mask, anchor_days=56, name="cb_clean_log_a56_nomkt"),
        "cb_lvl_mi_clean_log_d8": lambda: BoostedRate("catboost", "log_rpm", level="mi", train_filter=gross_outlier_mask, anchor_days=56, params=dict(depth=8), name="cb_lvl_mi_clean_log_d8"),
        "cb_lvl_mi_clean_log_lr03": lambda: BoostedRate("catboost", "log_rpm", level="mi", train_filter=gross_outlier_mask, anchor_days=56, params=dict(learning_rate=0.03, iterations=3000), name="cb_lvl_mi_clean_log_lr03"),
        "cb_lvl_mi_clean_log_nolane": lambda: BoostedRate("catboost", "log_rpm", level="mi", train_filter=gross_outlier_mask, anchor_days=56, drop=("lane",), name="cb_lvl_mi_clean_log_nolane"),
        "lgb_lvl_mi_clean_log_a56": lambda: BoostedRate("lightgbm", "log_rpm", level="mi", train_filter=gross_outlier_mask, anchor_days=56, name="lgb_lvl_mi_clean_log_a56"),
        "diag_quote_signal": lambda: BoostedRate("catboost", "log_rpm", level="mi", train_filter=gross_outlier_mask, anchor_days=56, drop=("lane",), diagnostic_raw=("quote_signal",), name="diag_quote_signal"),
        "champion": lambda: BoostedRate("catboost", "log_rpm", level="mi", train_filter=gross_outlier_mask, anchor_days=56, drop=("lane",), name="champion"),
        "fallback": lambda: BoostedRate("catboost", "log_rpm", level="mi", train_filter=gross_outlier_mask, drop=("lane",), name="fallback"),
        "x_trend_a56": lambda: BoostedRate("catboost", "log_rpm", level="mi_trend", train_filter=gross_outlier_mask, anchor_days=56, drop=("lane",), name="x_trend_a56"),
        "x_nomkt_a56_nolane": lambda: BoostedRate("catboost", "log_rpm", train_filter=gross_outlier_mask, anchor_days=56, drop=("lane",), name="x_nomkt_a56_nolane"),
        "lgb_rpm_mae": lambda: BoostedRate("lightgbm", "rpm_mae"),
        "lgb_log_rpm": lambda: BoostedRate("lightgbm", "log_rpm"),
    }


def run(names, folds, tag=""):
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_labeled(ROOT / "data" / "train_test.csv")
    reg = candidates()
    rows = []
    for fold in folds:
        tr, ev = split(df, fold)
        for name in names:
            t0 = time.time()
            m = reg[name]()
            if isinstance(m, BoostedRate):
                table = market_table(tr, ev)  # features only: daily index of train + eval dates
                m.fit(tr, market_table=table)
                pred = m.predict(ev, market_table=table)
            else:
                pred = m.fit(tr).predict(ev)
            rep = regression_report(ev[TARGET], pred)
            rep.update(candidate=name, fold=fold, n_train=len(tr), seconds=round(time.time() - t0, 1))
            rows.append(rep)
            pd.DataFrame({"load_id": ev["load_id"], "actual": ev[TARGET], "pred": pred}).to_csv(
                OUT / f"pred__{fold}__{name}.csv", index=False)
            print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rep.items()}), flush=True)
    res = pd.DataFrame(rows)
    path = OUT / f"metrics{tag}.csv"
    if path.exists():
        old = pd.read_csv(path)
        res = pd.concat([old[~old.set_index(["candidate", "fold"]).index.isin(res.set_index(["candidate", "fold"]).index)], res])
    res.to_csv(path, index=False)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["dev_fold1", "dev_fold2"])
    ap.add_argument("--candidates", nargs="+", required=True)
    a = ap.parse_args()
    run(a.candidates, a.folds)
