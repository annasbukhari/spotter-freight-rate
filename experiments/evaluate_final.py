"""Evaluate the shipped FinalModel spec on all three chronological folds against the
freight baseline, replay the December (narrow) schema, cohort errors, and a
weekly block bootstrap of the paired MAE difference."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from freight_rate.data import load_labeled, TARGET
from freight_rate.metrics import regression_report
from freight_rate.models import ShrunkRatePerMile, market_table
from freight_rate.pipeline import FinalModel
from freight_rate.validation import FOLDS, split

df = load_labeled(ROOT / "data" / "train_test.csv")
rows, cohorts, boot, replay = [], [], {}, {}
rng = np.random.default_rng(0)
for fold in FOLDS:
    tr, ev = split(df, fold)
    table = market_table(tr, ev)
    base = ShrunkRatePerMile().fit(tr).predict(ev)
    fm = FinalModel().fit(tr, table)
    pred = fm.predict(ev)
    comp = {k: m.predict(ev, market_table=table) for k, m in fm.components.items()}
    narrow = ev[["pickup", "delivery", "distance", "equipment", "weight", "date"]].copy()
    pn = fm.predict(narrow, table)
    replay[fold] = {"max_abs_diff_full_vs_december_schema": float(np.abs(pn - pred).max())}
    y = ev[TARGET].to_numpy()
    for name, p in [("shrunk_rpm_lane (baseline)", base), ("final blend", pred),
                    ("market component", comp["market"]), ("persistence component", comp["persistence"])]:
        r = regression_report(y, p); r.update(model=name, fold=fold)
        clean = np.abs(np.log(y / p)) < 0.5
        r["clean_mae"] = float(np.abs(p - y)[clean].mean())
        r["median_signed_pct"] = float(np.median((p - y) / y))
        rows.append(r)
    # paired weekly-block bootstrap: MAE(final) - MAE(baseline)
    d = np.abs(pred - y) - np.abs(base - y)
    wk = ev["date"].dt.isocalendar().week.to_numpy()
    weeks = np.unique(wk); s = pd.Series(d).groupby(wk).agg(["sum", "size"])
    stats = []
    for _ in range(2000):
        pick = rng.choice(weeks, len(weeks), replace=True)
        stats.append(s.loc[pick, "sum"].sum() / s.loc[pick, "size"].sum())
    boot[fold] = {"mean_diff": float(d.mean()), "ci95": [float(np.quantile(stats, .025)), float(np.quantile(stats, .975))], "n_weeks": int(len(weeks))}
    if fold == "locked_check" or fold == "dev_fold2":
        e = pred - y; ae = np.abs(e)
        trl = set(zip(tr.pickup, tr.delivery)); trc = set(tr.pickup) | set(tr.delivery)
        c = pd.DataFrame({"ae": ae, "spct": e / y, "out": np.abs(np.log(y / pred)) >= 0.5,
            "distance_band": pd.cut(ev.distance, [0, 250, 500, 1000, 2000, 4000]).astype(str).to_numpy(),
            "equipment": ev.equipment.to_numpy(),
            "weight_status": np.where(ev.weight.isna(), "missing", np.where(ev.weight < 0, "negative", "valid")),
            "market_index": np.where(ev.market_index.isna(), "missing", "present"),
            "novelty": np.where(~(ev.pickup.isin(trc) & ev.delivery.isin(trc)), "unseen city",
                       np.where([(a, b) in trl for a, b in zip(ev.pickup, ev.delivery)], "seen lane", "unseen lane")),
            "month": ev.date.dt.strftime("%Y-%m").to_numpy()})
        for col in ["distance_band", "equipment", "weight_status", "market_index", "novelty", "month"]:
            g = c.groupby(col).agg(n=("ae", "size"), mae=("ae", "mean"),
                                   clean_mae=("ae", lambda s: s[~c.loc[s.index, "out"]].mean()),
                                   median_signed_pct=("spct", "median"), gross_outlier_share=("out", "mean"))
            for k, r in g.iterrows():
                cohorts.append(dict(fold=fold, cohort=col, value=k, **r.to_dict()))
res = pd.DataFrame(rows)
res.to_csv(ROOT / "artifacts" / "final_spec_fold_results.csv", index=False)
pd.DataFrame(cohorts).to_csv(ROOT / "artifacts" / "cohort_errors.csv", index=False)
json.dump({"bootstrap_vs_baseline": boot, "december_schema_replay": replay}, open(ROOT / "artifacts" / "final_eval_extras.json", "w"), indent=1)
print(res[["fold", "model", "n", "mae", "clean_mae", "rmse", "wape", "bias", "median_signed_pct", "p90_ae"]].round(3).to_string(index=False))
print(json.dumps(boot, indent=1)); print(replay)
print(pd.DataFrame(cohorts).query("fold=='locked_check'").round(3).to_string(index=False))
