"""Reproducible data audit: schema, missingness, invalid values, duplicates,
city/lane coverage, coordinate consistency, quote_signal regimes, market index."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_labeled, load_template, load_unlabeled
from .validation import FOLDS, split


def _city_coords(df):
    parts = [df[[s, f"{s}_lat", f"{s}_lon"]].set_axis(["city", "lat", "lon"], axis=1) for s in ("pickup", "delivery")]
    return pd.concat(parts).drop_duplicates()


def run_audit(data_dir: Path, out_dir: Path) -> dict:
    tr = load_labeled(data_dir / "train_test.csv")
    va = load_unlabeled(data_dir / "validation.csv")
    tpl = load_template(data_dir / "validation_predictions_template.csv")
    r: dict = {}
    for name, d in (("train", tr), ("validation", va)):
        r[name] = {
            "rows": len(d), "date_min": str(d.date.min().date()), "date_max": str(d.date.max().date()),
            "unique_dates": int(d.date.nunique()), "ids_unique": bool(d.load_id.is_unique),
            "missing": {k: int(v) for k, v in d.isna().sum().items() if v},
            "negative_weight": int((d.weight < 0).sum()), "zero_weight": int((d.weight == 0).sum()),
            "equipment": d.equipment.value_counts().to_dict(),
            "pickup_cities": int(d.pickup.nunique()), "delivery_cities": int(d.delivery.nunique()),
            "directed_lanes": int(d.groupby(["pickup", "delivery"]).ngroups),
            "max_coords_per_city": int(_city_coords(d).groupby("city").size().max()),
            "exact_duplicate_feature_rows": int(d.drop(columns="load_id").duplicated().sum()),
            "business_key_duplicates": int(d.duplicated(["pickup", "delivery", "date", "equipment", "distance", "weight"]).sum()),
        }
    r["checks"] = {
        "validation_has_no_label": "posted_rate" not in va.columns,
        "train_validation_ids_disjoint": not (set(tr.load_id) & set(va.load_id)),
        "template_ids_match_validation": set(tpl.load_id) == set(va.load_id) and len(tpl) == len(va),
    }
    tl = set(zip(tr.pickup, tr.delivery))
    unseen = ~pd.Series([(p, d) in tl for p, d in zip(va.pickup, va.delivery)])
    tc, vc = _city_coords(tr), _city_coords(va)
    m = tc.merge(vc, on="city", suffixes=("_t", "_v"))
    r["cross_file"] = {
        "unseen_lanes": int(va[unseen.to_numpy()].groupby(["pickup", "delivery"]).ngroups),
        "rows_on_unseen_lanes": int(unseen.sum()),
        "new_cities": sorted(set(vc.city) - set(tc.city)),
        "rows_touching_new_cities": int((~va.pickup.isin(tc.city) | ~va.delivery.isin(tc.city)).sum()),
        "coordinate_mismatch_shared_cities": int(((m.lat_t - m.lat_v).abs() > 1e-6).sum()),
        "december_lane_train_rows": int(((tr.pickup == "Lexington") & (tr.delivery == "Fort Wayne")).sum()),
        "december_lane_dry_van_rows": int(((tr.pickup == "Lexington") & (tr.delivery == "Fort Wayne") & (tr.equipment == "Dry Van")).sum()),
    }
    # Target and quote_signal diagnostics (labeled data only).
    rpm = tr.posted_rate / tr.distance
    gap = (tr.quote_signal * tr.distance / tr.posted_rate - 1).abs()
    month = tr.date.dt.month
    r["target"] = {"rate_per_mile_quantiles": rpm.quantile([.001, .01, .5, .99, .999]).round(3).to_dict(),
                   "rpm_by_distance_band": rpm.groupby(pd.cut(tr.distance, [0, 150, 250, 400, 600, 1000, 1500, 2000, 4000]), observed=True).median().round(3).rename(str).to_dict()}
    med = rpm.groupby([tr.equipment, pd.qcut(tr.distance, 20)], observed=True).transform("median")
    ratio = rpm / med
    r["gross_outliers"] = {"share_above_2x": float((ratio > 2).mean()), "share_below_0.5x": float((ratio < 0.5).mean()),
                           "median_ratio_high": float(ratio[ratio > 2].median()), "median_ratio_low": float(ratio[ratio < 0.5].median())}
    r["quote_signal"] = {
        "share_within_3pct_of_rate_per_mile_by_month": (gap < 0.03).groupby(month).mean().round(3).to_dict(),
        "corr_with_rpm_by_month": {int(k): round(float(np.corrcoef(rpm[month == k], tr.quote_signal[month == k])[0, 1]), 3) for k in sorted(month.unique())},
        "daily_corr_with_log_distance": {
            "validation_mean": float(va.groupby("date").apply(lambda g: np.corrcoef(g.quote_signal, np.log(g.distance))[0, 1], include_groups=False).mean()),
        },
        "mean_by_equipment": {"train": tr.groupby("equipment").quote_signal.mean().round(3).to_dict(),
                              "validation": va.groupby("equipment").quote_signal.mean().round(3).to_dict()},
    }
    dcorr = tr.groupby("date").apply(lambda g: np.corrcoef(g.quote_signal, np.log(g.distance))[0, 1], include_groups=False)
    good_day = (gap < 0.03).groupby(tr.date).mean() > 0.5
    r["quote_signal"]["daily_corr_with_log_distance"]["train_exact_regime_days"] = float(dcorr[good_day].mean())
    r["quote_signal"]["daily_corr_with_log_distance"]["train_other_regime_days"] = float(dcorr[~good_day].mean())
    r["market_index"] = {
        "monthly_mean": {str(k.date()): round(v, 3) for k, v in pd.concat([tr, va]).set_index("date").market_index.resample("MS").mean().items()},
        "within_day_cv_mean": float(tr.groupby("date").market_index.agg(lambda s: s.std() / s.mean()).mean()),
        "corr_daily_mean_vs_daily_median_rpm": float(np.corrcoef(tr.groupby("date").market_index.mean(), rpm.groupby(tr.date).median())[0, 1]),
    }
    r["folds"] = {}
    for f in FOLDS:
        a, b = split(tr, f)
        r["folds"][f] = {"train_rows": len(a), "train_dates": [str(a.date.min().date()), str(a.date.max().date())],
                         "eval_rows": len(b), "eval_dates": [str(b.date.min().date()), str(b.date.max().date())],
                         "eval_unique_dates": int(b.date.nunique())}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit.json").write_text(json.dumps(r, indent=1, default=str))
    return r
