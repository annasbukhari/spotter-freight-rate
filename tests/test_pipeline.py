from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from freight_rate.data import DataError, load_december, load_labeled, load_unlabeled
from freight_rate.features import CityLookup, build_features, clean_weight
from freight_rate.models import BoostedRate, market_table
from freight_rate.pipeline import check_predictions
from freight_rate.validation import FOLDS, split

DATA = ROOT / "data"


@pytest.fixture(scope="module")
def train():
    return load_labeled(DATA / "train_test.csv")


@pytest.fixture(scope="module")
def val():
    return load_unlabeled(DATA / "validation.csv")


def test_clean_weight_rules():
    w = pd.Series([30000.0, -25000.0, np.nan])
    out = clean_weight(w)
    assert out.weight_clean.tolist()[:2] == [30000.0, 25000.0]
    assert np.isnan(out.weight_clean.iloc[2])
    assert out.weight_missing.tolist() == [0, 0, 1]
    assert out.weight_was_negative.tolist() == [0, 1, 0]


def test_strict_date_cutoffs(train):
    for fold in FOLDS:
        tr, ev = split(train, fold)
        assert tr.date.max() < ev.date.min()
        assert set(tr.load_id).isdisjoint(ev.load_id)


def test_validation_contract(train, val):
    assert "posted_rate" not in val.columns
    assert set(train.load_id).isdisjoint(val.load_id)
    tpl = pd.read_csv(DATA / "validation_predictions_template.csv")
    assert list(tpl.columns) == ["load_id", "predicted_rate"]
    assert set(tpl.load_id) == set(val.load_id) == {f"TE-{i:06d}" for i in range(1, 12001)}


def test_unseen_city_falls_back_to_row_coordinates(train, val):
    lookup = CityLookup.fit(train)
    new = val[~val.pickup.isin(lookup.coords)].head(5)
    assert len(new) > 0
    X = build_features(new, lookup)
    assert np.allclose(X.pickup_lat, new.pickup_lat)
    assert X[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].notna().all().all()


def test_december_schema_matches_full_schema(train, val):
    lookup = CityLookup.fit(train)
    rows = train[(train.pickup == "Lexington") & (train.delivery == "Fort Wayne")].head(3)
    narrow = rows[["pickup", "delivery", "distance", "equipment", "weight", "date"]]
    pd.testing.assert_frame_equal(build_features(rows, lookup), build_features(narrow, lookup))


def test_small_model_both_paths_finite(train, val):
    sub = train[train.date < "2025-03-01"]
    table = market_table(train, val)
    m = BoostedRate("catboost", "log_rpm", level="mi", anchor_days=56, drop=("lane",),
                    params=dict(iterations=50)).fit(sub, market_table=table)
    p = m.predict(val.head(500), market_table=table)
    check_predictions(p, 500, "validation")
    dec = load_december(DATA / "december_chart_inputs_original.csv")
    pdec = m.predict(dec, market_table=table)
    check_predictions(pdec, 31, "December")


def test_invalid_predictions_rejected():
    with pytest.raises(DataError):
        check_predictions(np.array([1.0, np.nan]), 2, "x")
    with pytest.raises(DataError):
        check_predictions(np.array([1.0, -3.0]), 2, "x")
    with pytest.raises(DataError):
        check_predictions(np.array([1.0]), 2, "x")


def test_labeled_loader_rejects_target_misuse(tmp_path, val):
    p = tmp_path / "v.csv"
    v = val.copy(); v["posted_rate"] = 1.0
    v.to_csv(p, index=False)
    with pytest.raises(DataError):
        load_unlabeled(p)


@pytest.mark.skipif(not (ROOT / "validation_predictions.csv").exists(), reason="run the pipeline first")
def test_exported_files():
    out = pd.read_csv(ROOT / "validation_predictions.csv")
    tpl = pd.read_csv(DATA / "validation_predictions_template.csv")
    assert list(out.columns) == ["load_id", "predicted_rate"]
    assert out.load_id.tolist() == tpl.load_id.tolist()
    assert np.isfinite(out.predicted_rate).all() and (out.predicted_rate > 0).all()
    dec = pd.read_csv(DATA / "december_chart_inputs.csv")
    orig = pd.read_csv(DATA / "december_chart_inputs_original.csv")
    pd.testing.assert_frame_equal(dec.drop(columns="predicted_rate"), orig.drop(columns="predicted_rate"))
    assert (dec.predicted_rate > 0).all() and len(dec) == 31
