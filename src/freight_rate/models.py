"""Baselines and gradient-boosted models with a common fit/predict interface.

Every model is fitted on a training frame only; all learned state (city lookup,
group medians, encoders) lives inside the fitted object, so chronological folds
cannot leak evaluation outcomes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TARGET
from .features import CAT_FEATURES, CityLookup, build_features

DIST_BINS = [0, 150, 250, 400, 600, 1000, 1500, 2000, np.inf]
MIN_PRED = 1.0  # dollars; positivity safeguard, counted at export time


def gross_outlier_mask(df: pd.DataFrame, low: float = 0.5, high: float = 2.0) -> pd.Series:
    """True for rows to KEEP in training. A row is a gross outlier when its posted
    rate is >2x or <0.5x the shrunk (equipment, distance band, lane) median fitted
    on the same training rows. About 1.4% of rows sit at ~3.5x or ~0.29x with no
    feature that predicts them; they stay in every evaluation."""
    base = ShrunkRatePerMile(use_lane=True).fit(df).predict(df)
    ratio = df[TARGET].to_numpy() / base
    return pd.Series((ratio >= low) & (ratio <= high), index=df.index)


class GlobalMedian:
    name = "global_median"

    def fit(self, df):
        self.value = float(df[TARGET].median())
        return self

    def predict(self, df, market_table=None):
        return np.full(len(df), self.value)


class ShrunkRatePerMile:
    """Median rate-per-mile by (equipment, distance band), optionally refined by
    (lane, equipment), each level shrunk toward its parent: est = (n*m + k*parent)/(n+k)."""

    def __init__(self, k: float = 20.0, use_lane: bool = True):
        self.k = k
        self.use_lane = use_lane
        self.name = "shrunk_rpm_lane" if use_lane else "shrunk_rpm"

    @staticmethod
    def _keys(df):
        band = pd.cut(df["distance"], DIST_BINS, labels=False)
        lane = df["pickup"].astype(str) + "|" + df["delivery"].astype(str)
        return band, lane

    def fit(self, df):
        rpm = df[TARGET] / df["distance"]
        band, lane = self._keys(df)
        self.glob = float(rpm.median())
        g_eq = rpm.groupby(df["equipment"]).agg(["median", "size"])
        self.eq = {e: (r["size"] * r["median"] + self.k * self.glob) / (r["size"] + self.k) for e, r in g_eq.iterrows()}
        g_eb = rpm.groupby([df["equipment"], band]).agg(["median", "size"])
        self.eb = {}
        for (e, b), r in g_eb.iterrows():
            p = self.eq.get(e, self.glob)
            self.eb[(e, b)] = (r["size"] * r["median"] + self.k * p) / (r["size"] + self.k)
        # Lane effect as a multiplicative ratio to the (equipment, band) level.
        ratio = rpm / np.array([self.eb[(e, b)] for e, b in zip(df["equipment"], band)])
        g_l = ratio.groupby(lane).agg(["median", "size"])
        self.lane = {l: (r["size"] * r["median"] + self.k * 1.0) / (r["size"] + self.k) for l, r in g_l.iterrows()}
        return self

    def predict(self, df, market_table=None):
        band, lane = self._keys(df)
        base = np.array([self.eb.get((e, b), self.eq.get(e, self.glob)) for e, b in zip(df["equipment"], band)])
        if self.use_lane:
            base = base * lane.map(self.lane).fillna(1.0).to_numpy()
        return np.maximum(base * df["distance"].to_numpy(), MIN_PRED)


T0 = pd.Timestamp("2025-01-01")


def day_market_index(df: pd.DataFrame, table: dict | None = None) -> pd.Series:
    """Daily market level: mean of the row-level market_index over all loads on
    the same date (the row value carries ~2.4% within-day noise around a shared
    daily level). Frames without market_index (December template) use a
    date-keyed table built from supplied feature files; dates absent from the
    table fall back to the nearest earlier known date."""
    if "market_index" in df.columns:
        mi = pd.to_numeric(df["market_index"], errors="coerce")
        day = mi.groupby(df["date"]).transform("mean")
        if table is not None:
            day = day.fillna(df["date"].map(table))
        return day
    if not table:
        raise ValueError("market table required for frames without market_index")
    s = pd.Series(table).sort_index()
    return pd.Series(s.reindex(df["date"].to_numpy(), method="ffill").to_numpy(), index=df.index)


def market_table(*frames: pd.DataFrame) -> dict:
    allf = pd.concat([f[["date", "market_index"]] for f in frames])
    return allf.groupby("date")["market_index"].mean().dropna().to_dict()


class MarketLevel:
    """log(rate per mile) ~ a + b*daily_market_index [+ c*days_since_2025-01-01],
    fitted with a Huber loss on training rows. Gives the boosted model a level it
    can extrapolate along, instead of freezing at the last seen leaf values."""

    def __init__(self, use_trend: bool):
        self.use_trend = use_trend

    def _design(self, df, table):
        cols = [day_market_index(df, table).to_numpy()]
        if self.use_trend:
            cols.append(((df["date"] - T0).dt.days / 365.0).to_numpy())
        return np.column_stack(cols)

    def fit(self, df, table=None):
        from sklearn.linear_model import HuberRegressor
        X = self._design(df, table)
        y = np.log(df[TARGET] / df["distance"]).to_numpy()
        ok = np.isfinite(X).all(1)
        self.reg = HuberRegressor(epsilon=1.35, alpha=0.0, max_iter=500).fit(X[ok], y[ok])
        self.fill = np.nanmedian(X, axis=0)
        return self

    def predict(self, df, table=None):
        X = self._design(df, table)
        X = np.where(np.isfinite(X), X, self.fill)
        return np.exp(self.reg.predict(X))


class BoostedRate:
    """Gradient boosting on rate per mile; predictions are converted to dollars.

    target='rpm_mae'  : rate-per-mile target, MAE loss, sample weight = distance
                        (this makes the training loss exactly dollar MAE).
    target='log_rpm'  : log rate-per-mile, RMSE loss, back-transformed with exp.
    target='dollar_mae': posted_rate directly with MAE loss.
    """

    def __init__(self, lib="catboost", target="rpm_mae", use_market=False, drop=(),
                 params=None, seed=42, train_filter=None, name=None, level=None,
                 day_market_feature=False, anchor_days=None, diagnostic_raw=()):
        self.lib, self.target, self.use_market = lib, target, use_market
        self.drop = tuple(drop)
        self.params = dict(params or {})
        self.seed = seed
        self.train_filter = train_filter
        self.level = level  # None | "mi" | "mi_trend"
        self.day_market_feature = day_market_feature
        # Recent-level anchor: rates drift upward beyond what the market index explains
        # (smooth, autocorrelated daily residual). For dates after the training cutoff,
        # multiply by exp(median in-sample log residual over the last `anchor_days`).
        self.anchor_days = anchor_days
        self.diagnostic_raw = tuple(diagnostic_raw)  # e.g. ("quote_signal",): ablation only, never shipped
        self.anchor = 0.0
        self.market_table = None
        self.name = name or f"{lib}_{target}{'_mkt' if use_market else ''}"

    def _X(self, df):
        X = build_features(df, self.lookup, use_market=self.use_market)
        if self.day_market_feature:
            X["day_market_index"] = day_market_index(df, self.market_table).to_numpy()
        for c in self.diagnostic_raw:
            X[c] = pd.to_numeric(df[c], errors="coerce").to_numpy()
        return X.drop(columns=[c for c in self.drop if c in X.columns])

    def _level(self, df):
        if self.level is None:
            return np.ones(len(df))
        return self.lvl.predict(df, self.market_table)

    def _y(self, df):
        lvl = self._level(df)
        rpm = df[TARGET] / df["distance"] / lvl
        if self.target == "rpm_mae":
            return rpm, df["distance"] * lvl
        if self.target == "log_rpm":
            return np.log(rpm), None
        if self.target == "dollar_mae":
            return df[TARGET], None
        raise ValueError(self.target)

    def fit(self, df, eval_df=None, market_table=None):
        if self.train_filter is not None:
            df = df[self.train_filter(df)]
        self.lookup = CityLookup.fit(df)
        self.market_table = market_table
        if self.level is not None:
            self.lvl = MarketLevel(use_trend=self.level == "mi_trend").fit(df, market_table)
        X, (y, w) = self._X(df), self._y(df)
        self.cats = [c for c in CAT_FEATURES if c in X.columns]
        evals = None
        if eval_df is not None:
            Xe, (ye, we) = self._X(eval_df), self._y(eval_df)
        if self.lib == "catboost":
            from catboost import CatBoostRegressor, Pool
            loss = "RMSE" if self.target == "log_rpm" else "MAE"
            p = dict(iterations=1500, learning_rate=0.06, depth=6, l2_leaf_reg=3, loss_function=loss,
                     random_seed=self.seed, thread_count=4, verbose=0, allow_writing_files=False)
            p.update(self.params)
            self.model = CatBoostRegressor(**p)
            pool = Pool(X, y, cat_features=self.cats, weight=w)
            if eval_df is not None:
                evals = Pool(Xe, ye, cat_features=self.cats, weight=we)
            self.model.fit(pool, eval_set=evals, use_best_model=False)
        elif self.lib == "lightgbm":
            import lightgbm as lgb
            Xl = X.copy()
            for c in self.cats:
                Xl[c] = Xl[c].astype("category")
            self.cat_levels = {c: Xl[c].cat.categories for c in self.cats}
            obj = "regression" if self.target == "log_rpm" else "l1"
            p = dict(n_estimators=1500, learning_rate=0.03, num_leaves=63, min_child_samples=30,
                     subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                     cat_smooth=20, objective=obj, random_state=self.seed, n_jobs=4, verbose=-1)
            p.update(self.params)
            self.model = lgb.LGBMRegressor(**p)
            self.model.fit(Xl, y, sample_weight=w)
        else:
            raise ValueError(self.lib)
        self.train_end = pd.Timestamp(df["date"].max())
        self.anchor = 0.0
        if self.anchor_days:
            recent = df[df["date"] > self.train_end - pd.Timedelta(days=self.anchor_days)]
            self.anchor = float(np.median(np.log(recent[TARGET].to_numpy() / self.predict(recent))))
        return self

    def _raw(self, df):
        X = self._X(df)
        if self.lib == "lightgbm":
            for c in self.cats:
                X[c] = pd.Categorical(X[c], categories=self.cat_levels[c])
        return np.asarray(self.model.predict(X), float)

    def predict(self, df, market_table=None):
        if market_table is not None:
            self.market_table = market_table
        raw = self._raw(df)
        if self.target == "log_rpm":
            raw = np.exp(raw)
        if self.target in ("rpm_mae", "log_rpm"):
            dollars = raw * self._level(df) * df["distance"].to_numpy()
        else:
            dollars = raw
        if self.anchor:
            future = (df["date"] > self.train_end).to_numpy()
            dollars = np.where(future, dollars * np.exp(self.anchor), dollars)
        return np.maximum(dollars, MIN_PRED)

    def staged_mae(self, df, step=100):
        """Dollar MAE by iteration count (CatBoost only), for choosing the refit budget."""
        X = self._X(df)
        out = {}
        for i, raw in enumerate(self.model.staged_predict(X, eval_period=step)):
            raw = np.asarray(raw)
            if self.target == "log_rpm":
                raw = np.exp(raw)
            d = raw if self.target == "dollar_mae" else raw * self._level(df) * df["distance"].to_numpy()
            out[(i + 1) * step] = float(np.abs(d - df[TARGET].to_numpy()).mean())
        return out
