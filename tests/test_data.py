"""
Data and pipeline checks (proposal Section 3.12: "unit tests and manual sanity checks at all transformation stages").

    python -m pytest tests -q

Covers the v2 dataset (completeness, physical ranges, feature construction, no look-ahead), the flood labels
(every flood day traceable to a cited source), the splits and the model outputs used by the dashboard.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "flood_dataset_workspace"
APP = ROOT / "app_data"
UNITS, DAYS = 17, 5479


@pytest.fixture(scope="session")
def d():
    df = pd.read_csv(DATA / "malaysia_flood_dataset_2010_2024_v2.csv", parse_dates=["date"], low_memory=False,
                     dtype={"ref_station_id": str, "candidate_id": str})
    return df.sort_values(["unit_id", "date"]).reset_index(drop=True)


@pytest.fixture(scope="session")
def pred():
    return pd.read_csv(APP / "predictions.csv", parse_dates=["date"])


# ------------------------------------------------------------------------------ completeness
def test_every_district_has_every_day(d):
    assert d.unit_id.nunique() == UNITS
    assert len(d) == UNITS * DAYS
    full = pd.date_range("2010-01-01", "2024-12-31")
    for u, g in d.groupby("unit_id"):
        assert g.date.tolist() == list(full), f"{u} has missing or extra days"


def test_no_duplicate_district_days(d):
    assert not d.duplicated(["date", "unit_id"]).any()


def test_only_expected_missing_values(d):
    na = d.isna().sum()
    lags = ["rain_lag1_mm", "catch_rain_lag1_mm", "discharge_lag1_m3s", "discharge_change_1d", "past_flood_days_365d"]
    targets = ["flood_next_day", "flood_within_3d", "flood_next_day_ext"]
    for c in lags + targets:
        assert na[c] == UNITS, f"{c}: expected only the {UNITS} first/last-day gaps, found {na[c]}"
    meta = ["flood_event_id", "event_uid", "target_event_uid", "label_confidence", "candidate_id"]
    assert na.drop(lags + targets + meta).sum() == 0


def test_documented_columns_match_file(d):
    dd = pd.read_csv(DATA / "data_dictionary.csv")
    assert set(dd.column) == set(d.columns)


# ------------------------------------------------------------------------------ physical ranges
@pytest.mark.parametrize("col, lo, hi", [
    ("rain_mm", 0, 400), ("catch_rain_mm", 0, 400), ("rain_imerg_mm", 0, 500), ("rain_chirps_mm", 0, 500), ("rain_max_1h_mm", 0, 150), ("temp_mean_c", 18, 34),
    ("rh_mean_pct", 30, 100), ("wind_max_kmh", 0, 120), ("discharge_m3s", 0, 20000),
    ("elev_centroid_m", -5, 2200), ("catchment_area_km2", 50, 20000), ("pop_density_km2", 1, 20000)])
def test_values_in_physical_range(d, col, lo, hi):
    assert d[col].between(lo, hi).all(), f"{col} outside [{lo}, {hi}]: {d[col].min()} .. {d[col].max()}"


def test_zero_river_flow_is_rare(d):
    # GloFAS gives exactly 0 on 5 known days (Klang 16-19 Feb 2014 drought, Gua Musang 8 Apr 2016); flag any growth
    assert (d.discharge_m3s <= 0).sum() <= 5


def test_mean_annual_rain_is_plausible(d):
    annual = d.groupby("unit_id").rain_mm.mean() * 365.25
    assert annual.between(1800, 4500).all(), annual.to_dict()


def test_east_coast_floods_peak_in_monsoon(d):
    e = d[(d.region == "east_coast") & (d.flood == 1)]
    assert e.date.dt.month.isin([11, 12, 1, 2]).mean() > 0.8


# ------------------------------------------------------------------------------ features use only the past
@pytest.mark.parametrize("n", [3, 7, 14, 30])
def test_rolling_rain_uses_days_up_to_today(d, n):
    expect = d.groupby("unit_id").rain_mm.transform(lambda s: s.rolling(n, min_periods=1).sum())
    assert np.allclose(expect, d[f"rain_{n}d_mm"], atol=0.01)


def test_lags_are_previous_day(d):
    assert np.allclose(d.groupby("unit_id").rain_mm.shift(1), d.rain_lag1_mm, equal_nan=True, atol=0.01)
    assert np.allclose(d.groupby("unit_id").discharge_m3s.shift(1), d.discharge_lag1_m3s, equal_nan=True, atol=0.01)


def test_antecedent_index_recursion(d):
    for _, g in d.groupby("unit_id"):
        r, api = g.rain_mm.values, g.api_k090.values
        assert np.allclose(api[1:], r[1:] + 0.9 * api[:-1], atol=0.05)


def test_flood_history_excludes_today(d):
    expect = d.groupby("unit_id").flood.transform(lambda s: s.shift(1).rolling(365, min_periods=1).sum())
    assert np.allclose(expect, d.past_flood_days_365d, equal_nan=True)


def test_target_is_tomorrows_flood(d):
    nxt = d.groupby("unit_id").flood.shift(-1)
    ok = nxt.notna()
    assert (nxt[ok] == d.flood_next_day[ok]).all()


def test_river_features_use_days_up_to_today(d):
    g = d.groupby("unit_id").discharge_m3s
    assert np.allclose(g.transform(lambda s: s.rolling(3, min_periods=1).max()), d.discharge_max_3d_m3s, atol=0.01)
    assert np.allclose(g.diff(), d.discharge_change_1d, equal_nan=True, atol=0.01)


def test_features_unchanged_when_future_is_removed(d):
    # rebuild the rolling features from data cut off at day t: day t's values must not change
    u = d[d.unit_id == "K05"].reset_index(drop=True)
    for cut in ("2014-12-22", "2021-12-17", "2024-11-30"):
        past = u[u.date <= cut]
        rebuilt = past.rain_mm.rolling(7, min_periods=1).sum().iloc[-1], past.discharge_m3s.rolling(3).max().iloc[-1]
        row = u[u.date == cut].iloc[0]
        assert np.isclose(rebuilt[0], row.rain_7d_mm, atol=0.01) and np.isclose(rebuilt[1], row.discharge_max_3d_m3s)


def test_satellite_rain_ends_before_the_target_day(d):
    # local day t must use the UTC day t-1 (ends 08:00 local on day t), never UTC day t (ends 08:00 on day t+1)
    import json
    cache = DATA / "cache_sat" / "imerg_K05_2014_2014.json"
    if not cache.exists():
        pytest.skip("satellite cache not present")
    utc = {pd.Timestamp(pd.to_datetime(a, format="%m/%d/%Y")): v for a, v in json.loads(cache.read_text())}
    k = d[d.unit_id == "K05"].set_index("date").rain_imerg_mm
    for day in ("2014-12-22", "2014-12-24", "2014-06-15"):
        t = pd.Timestamp(day)
        assert np.isclose(k[t], utc[t - pd.Timedelta(days=1)], atol=0.01)


def test_model_uses_no_label_metadata():
    from json import loads
    feats = set(loads((APP / "model_config.json").read_text())["features"])
    banned = {"flood", "flood_next_day", "flood_within_3d", "flood_ext", "label_status", "flood_event_id", "event_uid",
              "target_event_uid", "label_confidence", "candidate_id", "flood_proxy_q99", "use_for_training", "split"}
    assert not feats & banned


# ------------------------------------------------------------------------------ labels and splits
def test_every_flood_day_has_a_cited_source(d):
    ev = pd.read_csv(DATA / "flood_events.csv")
    assert ev.source_url.notna().all() and (ev.source_url.str.len() > 10).all()
    flood_units_events = set(zip(d.loc[d.flood == 1, "flood_event_id"], d.loc[d.flood == 1, "unit_id"]))
    assert flood_units_events <= set(zip(ev.event_id, ev.unit_id))


def test_flood_days_fall_inside_their_event_windows(d):
    ev = pd.read_csv(DATA / "flood_events.csv", parse_dates=["start_date", "end_date"])
    f = d[d.flood == 1].merge(ev, left_on=["flood_event_id", "unit_id"], right_on=["event_id", "unit_id"])
    assert f.date.between(f.start_date, f.end_date).all()


def test_unverified_days_are_not_trained_as_no_flood(d):
    nxt_status = d.groupby("unit_id").label_status.shift(-1)
    bad = (d.use_for_training == 1) & nxt_status.isin(["unverified_candidate", "flood_extended"])
    assert not bad.any()


def test_backtest_windows_are_held_out(d):
    b14 = d[d.split == "backtest_2014_kelantan"].date
    b21 = d[d.split == "backtest_2021_klang"].date
    assert b14.min() == pd.Timestamp("2014-11-15") and b14.max() == pd.Timestamp("2015-01-31")
    assert b21.min() == pd.Timestamp("2021-11-15") and b21.max() == pd.Timestamp("2022-01-15")


def test_cv_folds_are_year_blocks(d):
    t = d[d.split == "train_pool"]
    years = t.groupby("cv_fold").date.agg(lambda s: sorted(s.dt.year.unique()))
    assert years.loc[1] == list(range(2010, 2018)) and years.loc[5] == [2024]


# ------------------------------------------------------------------------------ model outputs
def test_predictions_cover_every_district_day(pred):
    assert len(pred) == UNITS * DAYS and not pred.duplicated(["date", "unit_id"]).any()


def test_probabilities_are_valid(pred):
    for m in ("xgboost", "random_forest", "rain_threshold", "climatology"):
        assert pred[f"p_{m}"].between(0, 1).all()
        assert pred[f"alarm_{m}"].isin([0, 1]).all()


def test_training_years_are_scored_out_of_fold(pred):
    t = pred[(pred.split == "train_pool") & (pred.use_for_training == 1)]
    assert (t.score_source == "out_of_fold").all()
    held = pred[pred.split.str.startswith("backtest")]
    assert (held.score_source == "final_model").all()


def test_dashboard_files_present():
    for f in ("predictions.csv", "cv_metrics.csv", "backtest_metrics.csv", "backtest_events.csv", "feature_importance.csv",
              "model_config.json", "xgboost_final.json", "districts.geojson", "unit_static.csv", "climatology.json"):
        assert (APP / f).exists(), f
