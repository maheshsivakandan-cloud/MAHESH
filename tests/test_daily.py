"""Checks on the daily 2025+ data written by daily_update.py."""
from pathlib import Path

import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1] / "app_data"
DAILY, RAW = APP / "daily_since_2025.csv", APP / "daily_raw_since_2025.csv"
pytestmark = pytest.mark.skipif(not DAILY.exists(), reason="daily_update.py has not run")


@pytest.fixture(scope="module")
def daily():
    return pd.read_csv(DAILY, parse_dates=["date"])


def test_starts_2025_and_complete(daily):
    assert daily.date.min() == pd.Timestamp("2025-01-01")
    per_day = daily.groupby("date").unit_id.nunique()
    assert (per_day == 17).all(), "every day should have all 17 districts"
    assert not daily.duplicated(["date", "unit_id"]).any()


def test_no_gaps(daily):
    days = pd.date_range(daily.date.min(), daily.date.max())
    assert daily.date.nunique() == len(days)


def test_values_in_range(daily):
    assert daily.rain_mm.between(0, 1000).all()
    assert daily["index"].between(0, 100).all()
    assert daily.p.between(0, 1).all()
    assert set(daily.level) <= {"Normal", "Alert", "Warning", "Danger"}


def test_matches_training_data_where_they_overlap():
    """Same source and processing as the training dataset: Nov-Dec 2024 must agree."""
    raw = pd.read_csv(RAW, parse_dates=["date"])
    pred = pd.read_csv(APP / "predictions.csv", parse_dates=["date"], usecols=["date", "unit_id", "rain_mm"])
    m = raw.merge(pred, on=["date", "unit_id"], suffixes=("_new", "_train"))
    assert len(m) > 500
    assert (m.rain_mm_new - m.rain_mm_train).abs().max() < 0.5


def test_flood_labels_follow_reports(daily):
    rec = pd.read_csv(APP / "recent_flood_reports.csv")
    days = rec.assign(date=rec.report_dates.str.split(";")).explode("date")
    days = days[pd.to_datetime(days.date) <= daily.date.max()]
    m = days.assign(date=pd.to_datetime(days.date)).merge(daily, on=["date", "unit_id"])
    assert (m.flood == 1).all()
    nxt = daily.sort_values(["unit_id", "date"])
    assert (nxt.groupby("unit_id").flood.shift(-1).fillna(0).astype(int).values == nxt.flood_next_day.values).all()
