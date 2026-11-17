"""
Live next-day flood outlook: builds the model's features from current Open-Meteo weather (last 45 days plus
a 3-day forecast) and GloFAS river-discharge forecasts, then scores them with the final XGBoost model.

The features are built the same way as in the training data. Two differences to keep in mind:
  * The weather comes from operational forecast models, not ERA5 reanalysis, so rainfall amounts can differ.
  * Flood history for the last 365 days is not known live, so past_flood_days_365d is set to 0.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from xgboost import XGBClassifier

APP = Path(__file__).resolve().parent / "app_data"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FLOOD_URL = "https://flood-api.open-meteo.com/v1/flood"
TZ = "Asia/Kuala_Lumpur"
PAST_DAYS, FORECAST_DAYS = 45, 3


def _get(url, params, tries=3, timeout=25):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            js = r.json()
            if r.status_code == 200 and not (isinstance(js, dict) and js.get("error")):
                return js if isinstance(js, list) else [js]
            last = js.get("reason", r.text[:200]) if isinstance(js, dict) else r.text[:200]
        except (requests.RequestException, ValueError) as e:
            last = str(e)
        time.sleep(3 * (i + 1))                               # shared cloud IPs hit "too many concurrent requests"
    raise RuntimeError(f"Open-Meteo did not respond: {last}")


def _weather(points, hourly):
    """Daily (and optionally hourly) weather for many (lat, lon) points, 20 per request."""
    out = []
    for i in range(0, len(points), 20):
        chunk = points[i:i + 20]
        params = {"latitude": ",".join(f"{la:.3f}" for la, lo in chunk),
                  "longitude": ",".join(f"{lo:.3f}" for la, lo in chunk),
                  "daily": "precipitation_sum,temperature_2m_mean,relative_humidity_2m_mean,wind_speed_10m_max"
                  if hourly else "precipitation_sum",
                  "past_days": PAST_DAYS, "forecast_days": FORECAST_DAYS, "timezone": TZ}
        if hourly:
            params["hourly"] = "precipitation"
        out += _get(FORECAST_URL, params)
    return out


def _api(r, k=0.90):
    out = np.zeros(len(r))
    for j in range(len(r)):
        out[j] = r[j] + (k * out[j - 1] if j else 0)
    return out


def _rain_block(s, pre):
    s = s.fillna(0)
    f = {f"{pre}_mm": s, f"{pre}_lag1_mm": s.shift(1)}
    for n in (3, 7, 14, 30):
        f[f"{pre}_{n}d_mm"] = s.rolling(n, min_periods=1).sum()
    f["api_k090" if pre == "rain" else "catch_api_k090"] = pd.Series(_api(s.values), index=s.index)
    return pd.DataFrame(f)


def risk_index(p, thr):
    """0-100 index: 50 at the coast's alarm threshold, so both coasts read on one scale."""
    p, thr = np.asarray(p, float), np.asarray(thr, float)
    return np.where(p < thr, 50 * p / thr, 50 + 50 * (p - thr) / (1 - thr)).clip(0, 100)


def risk_level(p, thr):
    """JPS-style level names on the risk index: Normal <25, Alert <50, Warning <75, Danger 75+."""
    i = risk_index(p, thr)
    return np.select([i < 25, i < 50, i < 75], ["Normal", "Alert", "Warning"], "Danger")


RAW_COLS = ["rain_mm", "rain_max_1h_mm", "rain_max_3h_mm", "catch_rain_mm", "discharge_m3s",
            "temp_mean_c", "rh_mean_pct", "wind_max_kmh"]


def hourly_maxima(times, values):
    """Daily maximum 1-hour and 3-hour rain (local time) from an hourly series."""
    h = pd.Series(values, index=pd.to_datetime(times), dtype=float).fillna(0)
    return pd.DataFrame({"rain_max_1h_mm": h.resample("D").max(),
                         "rain_max_3h_mm": h.rolling(3, min_periods=1).sum().resample("D").max()})


def features_from_raw(raw, past_floods=None):
    """Model inputs from raw daily weather, one row per district-day, built the same way as the training data.
    raw: date, unit_id and RAW_COLS. past_floods: optional {unit_id: Series of 0/1 flood days by date} used for
    past_flood_days_365d (0 when unknown)."""
    static = pd.read_csv(APP / "unit_static.csv").set_index("unit_id")
    clim = json.loads((APP / "climatology.json").read_text())
    q = np.linspace(0, 1, 1001)
    frames = []
    for u, g in raw.groupby("unit_id"):
        g = g.set_index("date").sort_index()
        idx = g.index
        rain = g.rain_mm.astype(float)
        x = _rain_block(rain, "rain")
        x["rain_max_7d_mm"] = rain.fillna(0).rolling(7, min_periods=1).max()
        x["rain_pct_rank"] = np.interp(rain.fillna(0), clim[u]["rain_q"], q)
        x["rain_max_1h_mm"] = g.rain_max_1h_mm
        x["rain_max_3h_mm"] = g.rain_max_3h_mm
        x["rain_max_3h_7d_mm"] = x.rain_max_3h_mm.rolling(7, min_periods=1).max()
        x = x.join(_rain_block(g.catch_rain_mm.astype(float), "catch_rain"))
        q_s = g.discharge_m3s.astype(float)
        x["discharge_m3s"] = q_s
        x["discharge_lag1_m3s"] = q_s.shift(1)
        x["discharge_change_1d"] = q_s.diff()
        x["discharge_max_3d_m3s"] = q_s.rolling(3, min_periods=1).max()
        x["discharge_ratio_to_median"] = q_s / clim[u]["discharge_median"]
        for c in ("temp_mean_c", "rh_mean_pct", "wind_max_kmh"):
            x[c] = g[c]
        for c in static.columns:
            x[c] = static.loc[u, c]
        x["month"], x["doy"] = idx.month, idx.dayofyear
        x["ne_monsoon"] = idx.month.isin([11, 12, 1, 2, 3]).astype(int)
        pf = (past_floods or {}).get(u)
        if pf is None:
            x["past_flood_days_365d"] = 0
        else:                                   # flood days in the 365 days before today (today excluded)
            full = pf.reindex(pd.date_range(min(pf.index.min(), idx.min()), idx.max()), fill_value=0)
            x["past_flood_days_365d"] = full.shift(1).rolling(365, min_periods=1).sum().reindex(idx).fillna(0).values
        x["unit_id"] = u
        x["rain_7d_rank"] = np.interp(x.rain_7d_mm, clim[u]["rain7_q"], q)
        frames.append(x.rename_axis("date").reset_index())
    return pd.concat(frames, ignore_index=True)


def score(f):
    """Add the final XGBoost model's probability, risk index and level to a feature table."""
    cfg = json.loads((APP / "model_config.json").read_text())
    model = XGBClassifier()
    model.load_model(APP / "xgboost_final.json")
    feats = cfg["features"]
    # satellite rain (IMERG/CHIRPS) is not available for forecast days: use the forecast rain in its place
    stand_in = {"rain_imerg_mm": "rain_mm", "imerg_3d_mm": "rain_3d_mm", "imerg_7d_mm": "rain_7d_mm",
                "imerg_max_7d_mm": "rain_max_7d_mm", "imerg_api_k090": "api_k090", "rain_chirps_mm": "rain_mm"}
    for c in feats:
        if c not in f:
            f[c] = f[stand_in[c]] if c in stand_in else 0.0
    f["p"] = model.predict_proba(f[feats].astype(float).fillna(0))[:, 1]
    thr = f.region.map(cfg["thresholds"]["xgboost"])
    f["threshold"] = thr
    f["index"] = risk_index(f.p, thr)
    f["level"] = risk_level(f.p, thr)
    f["for_date"] = f.date + pd.Timedelta(days=1)          # features on day t -> risk for day t+1
    return f


def build_outlook():
    static = pd.read_csv(APP / "unit_static.csv").set_index("unit_id")
    cpts = json.loads((APP / "catchment_points.json").read_text())
    units = list(static.index)
    dist_js = _weather([(static.loc[u, "lat"], static.loc[u, "lon"]) for u in units], hourly=True)
    uniq = sorted({(round(la, 3), round(lo, 3)) for P in cpts.values() for lo, la in P})
    catch_js = dict(zip(uniq, _weather(uniq, hourly=False)))
    flow_js = _get(FLOOD_URL, {"latitude": ",".join(f"{static.loc[u, 'discharge_cell_lat']:.2f}" for u in units),
                               "longitude": ",".join(f"{static.loc[u, 'discharge_cell_lon']:.2f}" for u in units),
                               "daily": "river_discharge", "past_days": PAST_DAYS, "forecast_days": FORECAST_DAYS})

    today = pd.Timestamp.now(tz=TZ).normalize().tz_localize(None)
    rows = []
    for u, w, fl in zip(units, dist_js, flow_js):
        d = w["daily"]
        idx = pd.to_datetime(d["time"])
        x = pd.DataFrame({"rain_mm": d["precipitation_sum"], "temp_mean_c": d["temperature_2m_mean"],
                          "rh_mean_pct": d["relative_humidity_2m_mean"], "wind_max_kmh": d["wind_speed_10m_max"]},
                         index=idx, dtype=float)
        x = x.join(hourly_maxima(w["hourly"]["time"], w["hourly"]["precipitation"]))
        x["catch_rain_mm"] = pd.concat([pd.Series(catch_js[(round(la, 3), round(lo, 3))]["daily"]["precipitation_sum"],
                                                  index=pd.to_datetime(catch_js[(round(la, 3), round(lo, 3))]["daily"]["time"]),
                                                  dtype=float) for lo, la in cpts[u]], axis=1).mean(axis=1).reindex(idx)
        x["discharge_m3s"] = pd.Series(fl["daily"]["river_discharge"], index=pd.to_datetime(fl["daily"]["time"]),
                                       dtype=float).reindex(idx)
        x["unit_id"] = u
        rows.append(x.rename_axis("date").reset_index())
    f = score(features_from_raw(pd.concat(rows, ignore_index=True)))
    f["is_forecast"] = f.date > today
    f.attrs["fetched"] = pd.Timestamp.now(tz=TZ).strftime("%d %b %Y, %H:%M MYT")
    f.attrs["today"] = today
    return f
