"""Feature contract shared by the final-validation and December inference paths.

Only inputs present in BOTH prediction schemas are used directly
(pickup, delivery, distance, equipment, weight, date). City coordinates are
looked up from a table fitted on the training rows (with the supplied row
coordinates used for cities the table has never seen), so the December rows,
which carry no coordinates, follow the same contract.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CAT_FEATURES = ["pickup", "delivery", "lane", "equipment"]
NUM_FEATURES = [
    "distance", "log_distance", "weight_clean", "weight_missing", "weight_was_negative",
    "dow", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "straight_line_miles", "circuity",
]
OPTIONAL_MARKET = ["market_index"]


def clean_weight(weight: pd.Series) -> pd.DataFrame:
    """Negative weights mirror the positive distribution (5k-47.5k lb), so they are
    treated as sign errors and the magnitude is kept; missing stays NaN (native
    handling by the model) with an explicit indicator."""
    w = pd.to_numeric(weight, errors="coerce")
    return pd.DataFrame({
        "weight_clean": w.abs(),
        "weight_missing": w.isna().astype(int),
        "weight_was_negative": (w < 0).astype(int),
    }, index=weight.index)


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


@dataclass
class CityLookup:
    coords: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "CityLookup":
        parts = []
        for side in ("pickup", "delivery"):
            parts.append(df[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1))
        table = pd.concat(parts).groupby("city")[["lat", "lon"]].median()
        return cls({c: (r.lat, r.lon) for c, r in table.iterrows()})

    def resolve(self, df: pd.DataFrame, side: str) -> pd.DataFrame:
        known = df[side].map(lambda c: self.coords.get(c, (np.nan, np.nan)))
        lat = known.map(lambda t: t[0]).astype(float)
        lon = known.map(lambda t: t[1]).astype(float)
        # Unseen city: fall back to the coordinates on the row itself if supplied.
        if f"{side}_lat" in df.columns:
            lat = lat.fillna(pd.to_numeric(df[f"{side}_lat"], errors="coerce"))
            lon = lon.fillna(pd.to_numeric(df[f"{side}_lon"], errors="coerce"))
        return pd.DataFrame({f"{side}_lat": lat, f"{side}_lon": lon}, index=df.index)


def build_features(df: pd.DataFrame, lookup: CityLookup, use_market: bool = False) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["pickup"] = df["pickup"].astype(str)
    out["delivery"] = df["delivery"].astype(str)
    out["lane"] = out["pickup"] + " -> " + out["delivery"]
    out["equipment"] = df["equipment"].astype(str)
    out["distance"] = df["distance"].astype(float)
    out["log_distance"] = np.log(out["distance"])
    out = out.join(clean_weight(df["weight"]))
    out["dow"] = df["date"].dt.dayofweek
    out = out.join(lookup.resolve(df, "pickup")).join(lookup.resolve(df, "delivery"))
    sl = haversine_miles(out.pickup_lat, out.pickup_lon, out.delivery_lat, out.delivery_lon)
    out["straight_line_miles"] = sl
    out["circuity"] = out["distance"] / np.maximum(sl, 25.0)
    cols = CAT_FEATURES + NUM_FEATURES
    if use_market:
        out["market_index"] = pd.to_numeric(df["market_index"], errors="coerce")
        cols = cols + OPTIONAL_MARKET
    return out[cols]
