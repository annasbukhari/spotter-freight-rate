"""Cold-start replay on dev_fold2: hide all training history for 8 randomly chosen
cities (seeded, chosen without looking at outcomes) and score eval rows by novelty."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from freight_rate.data import load_labeled, TARGET
from freight_rate.models import BoostedRate, ShrunkRatePerMile, gross_outlier_mask, market_table
from freight_rate.validation import split

df = load_labeled(ROOT / "data" / "train_test.csv")
tr, ev = split(df, "dev_fold2")
cities = sorted(set(df.pickup) | set(df.delivery))
hidden = list(np.random.default_rng(7).choice(cities, 8, replace=False))
mask = tr.pickup.isin(hidden) | tr.delivery.isin(hidden)
tr_cs = tr[~mask]
seen_lanes = set(zip(tr_cs.pickup, tr_cs.delivery))
ev = ev.copy()
ev["novelty"] = np.where(ev.pickup.isin(hidden) | ev.delivery.isin(hidden), "unseen city",
                np.where([(p, d) in seen_lanes for p, d in zip(ev.pickup, ev.delivery)], "seen lane", "unseen lane, seen cities"))
table = market_table(tr, ev)
rows = []
for name, m in {
    "shrunk_rpm_lane": ShrunkRatePerMile(),
    "champion": BoostedRate("catboost", "log_rpm", level="mi", train_filter=gross_outlier_mask, anchor_days=56, drop=("lane",)),
    "champion_with_lane": BoostedRate("catboost", "log_rpm", level="mi", train_filter=gross_outlier_mask, anchor_days=56),
}.items():
    if isinstance(m, BoostedRate):
        m.fit(tr_cs, market_table=table); p = m.predict(ev, market_table=table)
    else:
        p = m.fit(tr_cs).predict(ev)
    e = p - ev[TARGET].to_numpy()
    for g, idx in ev.groupby("novelty").groups.items():
        sel = ev.index.get_indexer(idx)
        ae = np.abs(e[sel]); clean = np.abs(np.log(ev[TARGET].to_numpy()[sel] / p[sel])) < 0.5
        rows.append(dict(model=name, cohort=g, n=len(sel), mae=ae.mean(), clean_mae=ae[clean].mean(),
                         median_signed_pct=float(np.median(e[sel] / ev[TARGET].to_numpy()[sel]))))
out = pd.DataFrame(rows)
out.to_csv(ROOT / "artifacts" / "cold_start_replay.csv", index=False)
print("hidden cities:", hidden)
print(out.round(3).to_string(index=False))
