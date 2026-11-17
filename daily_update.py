"""
Daily data update, run by .github/workflows/daily-update.yml (twice a day) or by hand:

    python daily_update.py            # all three steps
    python daily_update.py weather    # or: jkm, news

1. weather  Observed rain, river flow and weather for every district-day from 1 Jan 2025 to yesterday, scored with
            the final XGBoost model (the model is NOT retrained). Rain, wind, temperature and humidity are ERA5 from
            the Open-Meteo archive, the same source as the training data; ERA5 arrives about 5 days late, so the most
            recent days use Open-Meteo's forecast-model analysis until ERA5 replaces them on a later run. River flow
            is GloFAS. Satellite rain is not available, so forecast rain stands in for it (as on the live page).
            -> app_data/daily_raw_since_2025.csv (raw weather), app_data/daily_since_2025.csv (features + risk)
2. jkm      Snapshot of flood relief centres (PPS) open now, by district, from the public JKM InfoBencana page.
            An open relief centre in a study district counts as an official flood signal for that day.
            -> app_data/jkm_relief_centres.csv (one row per date and district, appended)
3. news     Flood news from Google News RSS whose headline names a study district and describes an actual flood
            (forecasts and preparedness stories are filtered out). These are UNCONFIRMED until reviewed and moved to
            recent_flood_reports.csv by hand.
            -> app_data/flood_news_candidates.csv (appended, de-duplicated)

Nothing personal is sent: plain GET requests with a generic user agent.
"""
import io
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from live import FLOOD_URL, FORECAST_URL, RAW_COLS, TZ, _get, features_from_raw, hourly_maxima, score

HERE = Path(__file__).resolve().parent
APP = HERE / "app_data"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
START = pd.Timestamp("2025-01-01")
WARMUP = pd.Timestamp("2024-11-15")          # rolling sums need 30 days of history before 1 Jan 2025
ERA5_LAG_DAYS = 6
UA = {"User-Agent": "Mozilla/5.0 (flood-research-dashboard)"}
RAW_FILE, DAILY_FILE = APP / "daily_raw_since_2025.csv", APP / "daily_since_2025.csv"
JKM_FILE, NEWS_FILE = APP / "jkm_relief_centres.csv", APP / "flood_news_candidates.csv"
JPS_FILE = APP / "jps_river_status.csv"
JKM_URL = "https://infobencanajkmv2.jkm.gov.my/landing/index.php?b=0&a=0"

DISTRICT_IDS = {"kota bharu": "K01", "kota baharu": "K01", "pasir mas": "K02", "tanah merah": "K03",
                "machang": "K04", "kuala krai": "K05", "gua musang": "K06", "kuala terengganu": "T01",
                "hulu terengganu": "T02", "dungun": "T03", "besut": "T04", "klang": "W01", "petaling": "W02",
                "kuala lumpur": "W03", "gombak": "W04", "hulu langat": "L01", "sepang": "L02", "kuala langat": "L03"}
# places named in headlines -> district (Klang Valley / Lembah Klang are removed before matching)
NEWS_PLACES = {
    "K01": ["kota bharu", "kota baharu"], "K02": ["pasir mas", "rantau panjang"], "K03": ["tanah merah"],
    "K04": ["machang"], "K05": ["kuala krai"], "K06": ["gua musang"], "T01": ["kuala terengganu"],
    "T02": ["hulu terengganu", "kuala berang"], "T03": ["dungun"], "T04": ["besut", "jerteh"],
    "W01": ["klang", "kapar"], "W02": ["petaling", "shah alam", "subang", "puchong", "kelana jaya", "sri muda",
                                       "i-city", "sungai buloh", "seksyen 13", "section 13"],
    "W03": ["kuala lumpur", "kuchai lama", "segambut", "kepong", "setapak", "wangsa maju", "sentul", "bangsar",
            "jalan tun razak", "jalan loke yew", "kampung baru", "dbkl"],
    "W04": ["gombak", "rawang", "selayang", "batu caves"], "L01": ["hulu langat", "kajang", "semenyih", "bangi"],
    "L02": ["sepang", "cyberjaya", "dengkil"], "L03": ["kuala langat", "banting", "jenjarom"]}
NEWS_QUERIES = [("banjir Kelantan", "ms"), ("banjir Terengganu", "ms"), ("banjir kilat Selangor", "ms"),
                ("banjir kilat Kuala Lumpur", "ms"), ("banjir Shah Alam", "ms"), ("banjir Klang", "ms"),
                ("flood Kelantan", "en"), ("flood Terengganu", "en"), ("flash flood Selangor", "en"),
                ("flash flood Kuala Lumpur", "en"), ("flash flood Shah Alam", "en"), ("flash flood Klang", "en")]
IMPACT = re.compile(r"flash flood|floods? hit|flooded|flooding|evacuat|inundat|submerged|waterlogged|relief cent|"
                    r"victims|banjir kilat|dinaiki air|mangsa|dipindahkan|terjejas|ditenggelami|\bpps\b|"
                    r"pusat pemindahan|dilanda banjir|landa banjir", re.I)
NOT_EVENT = re.compile(r"diramal|ramalan|berisiko|risiko|bersedia|siap ?siaga|persiapan|kesiapsiagaan|forecast|"
                       r"\brisk|prepar|belanjawan|budget|projek|project|mitigasi|mitigation|hotspot|titik banjir|"
                       r"\b2014\b|\b2021\b|anniversary|insurance|insurans|bekalan|supplies|psikolog|latihan|drill",
                       re.I)


def today_myt():
    return pd.Timestamp.now(tz=TZ).normalize().tz_localize(None)


def unit_table():
    s = pd.read_csv(APP / "unit_static.csv")
    ev = pd.read_csv(APP / "flood_events.csv")
    s["state"] = s.unit_id.map(ev.drop_duplicates("unit_id").set_index("unit_id").state)
    return s.set_index("unit_id")


# ============================================================================== 1. weather, river flow, risk
def _points_request(url, points, params):
    out = []
    for i in range(0, len(points), 20):
        chunk = points[i:i + 20]
        p = dict(params, latitude=",".join(f"{la:.3f}" for la, lo in chunk),
                 longitude=",".join(f"{lo:.3f}" for la, lo in chunk))
        out += _get(url, p, tries=5, timeout=120)       # long ranges with hourly data can take a while
        time.sleep(1)
    return out


def _district_frame(js, u, flow=None):
    d = js["daily"]
    idx = pd.to_datetime(d["time"])
    x = pd.DataFrame({"rain_mm": d["precipitation_sum"], "temp_mean_c": d.get("temperature_2m_mean"),
                      "rh_mean_pct": d.get("relative_humidity_2m_mean"), "wind_max_kmh": d.get("wind_speed_10m_max")},
                     index=idx, dtype=float)
    x = x.join(hourly_maxima(js["hourly"]["time"], js["hourly"]["precipitation"]))
    x.loc[x.rain_mm.isna(), ["rain_max_1h_mm", "rain_max_3h_mm"]] = np.nan     # hourly nulls became 0
    x["unit_id"] = u
    return x


def fetch_raw(a, z, archive):
    """Raw daily weather for all districts between a and z: ERA5 archive, or the forecast API's recent past."""
    us = unit_table()
    cpts = json.loads((APP / "catchment_points.json").read_text())
    units = list(us.index)
    daily = "precipitation_sum,temperature_2m_mean,relative_humidity_2m_mean,wind_speed_10m_max"
    if archive:
        url, base = ARCHIVE_URL, {"start_date": f"{a:%Y-%m-%d}", "end_date": f"{z:%Y-%m-%d}", "models": "era5",
                                  "timezone": TZ}
    else:
        url, base = FORECAST_URL, {"start_date": f"{a:%Y-%m-%d}", "end_date": f"{z:%Y-%m-%d}", "timezone": TZ}
    dist = _points_request(url, [(us.loc[u, "lat"], us.loc[u, "lon"]) for u in units],
                           dict(base, daily=daily, hourly="precipitation"))
    uniq = sorted({(round(la, 3), round(lo, 3)) for P in cpts.values() for lo, la in P})
    catch = dict(zip(uniq, _points_request(url, uniq, dict(base, daily="precipitation_sum"))))
    rows = []
    for u, js in zip(units, dist):
        x = _district_frame(js, u)
        x["catch_rain_mm"] = pd.concat([pd.Series(catch[(round(la, 3), round(lo, 3))]["daily"]["precipitation_sum"],
                                                  index=pd.to_datetime(catch[(round(la, 3), round(lo, 3))]["daily"]["time"]),
                                                  dtype=float) for lo, la in cpts[u]], axis=1).mean(axis=1).reindex(x.index)
        rows.append(x.rename_axis("date").reset_index())
    raw = pd.concat(rows, ignore_index=True)
    raw["weather_source"] = "era5" if archive else "forecast_analysis"
    return raw.dropna(subset=["rain_mm"])


def fetch_flow(a, z):
    us = unit_table()
    units = list(us.index)
    js = _get(FLOOD_URL, {"latitude": ",".join(f"{us.loc[u, 'discharge_cell_lat']:.2f}" for u in units),
                          "longitude": ",".join(f"{us.loc[u, 'discharge_cell_lon']:.2f}" for u in units),
                          "daily": "river_discharge", "start_date": f"{a:%Y-%m-%d}", "end_date": f"{z:%Y-%m-%d}"},
               tries=5, timeout=120)
    return pd.concat([pd.DataFrame({"date": pd.to_datetime(j["daily"]["time"]), "unit_id": u,
                                    "discharge_m3s": j["daily"]["river_discharge"]}) for u, j in zip(units, js)])


def flood_days():
    """Known flood days by district: verified 2024 days from the dataset, 2025-26 reports, JKM relief centres."""
    out = []
    pred = pd.read_csv(APP / "predictions.csv", usecols=["date", "unit_id", "flood"], parse_dates=["date"])
    out.append(pred[(pred.flood == 1) & (pred.date >= "2024-01-01")].assign(flood_source="verified record")
               [["date", "unit_id", "flood_source"]])
    rec = APP / "recent_flood_reports.csv"
    if rec.exists():
        r = pd.read_csv(rec)
        r = r.assign(date=r.report_dates.astype(str).str.split(";")).explode("date")
        out.append(pd.DataFrame({"date": pd.to_datetime(r.date), "unit_id": r.unit_id,
                                 "flood_source": "flood report"}))
    if JKM_FILE.exists():
        j = pd.read_csv(JKM_FILE, parse_dates=["date"])
        j = j[j.disaster.str.lower().str.contains("banjir") & j.unit_id.notna()]
        out.append(j.assign(flood_source="JKM relief centre open")[["date", "unit_id", "flood_source"]])
    f = pd.concat(out, ignore_index=True)
    return f.groupby(["date", "unit_id"]).flood_source.agg(lambda s: "; ".join(sorted(set(s)))).reset_index()


def update_weather():
    yesterday = today_myt() - pd.Timedelta(days=1)
    era5_end = today_myt() - pd.Timedelta(days=ERA5_LAG_DAYS)
    old = pd.read_csv(RAW_FILE, parse_dates=["date"]) if RAW_FILE.exists() else pd.DataFrame()
    if old.empty:
        a = WARMUP
    else:                                      # refetch from the first day that is not final ERA5 yet
        not_final = old[old.weather_source != "era5"].date
        a = (not_final.min() if len(not_final) else old.date.max() + pd.Timedelta(days=1)) - pd.Timedelta(days=2)
    parts = []
    if a <= era5_end:
        print(f"  ERA5 archive {a:%Y-%m-%d} to {era5_end:%Y-%m-%d}", flush=True)
        parts.append(fetch_raw(a, era5_end, archive=True))
    n_units = len(unit_table())
    got = parts[0].groupby("date").unit_id.nunique() if parts else pd.Series(dtype=int)
    full = got[got == n_units].index
    b = full.max() + pd.Timedelta(days=1) if len(full) else a   # first day ERA5 does not cover yet
    if b <= yesterday:
        b = max(b, yesterday - pd.Timedelta(days=88))          # the forecast API keeps about 3 months of past days
        print(f"  Forecast analysis {b:%Y-%m-%d} to {yesterday:%Y-%m-%d}", flush=True)
        parts.append(fetch_raw(b, yesterday, archive=False))
    new = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not new.empty:
        new = new.sort_values("weather_source").drop_duplicates(["date", "unit_id"], keep="first")  # era5 wins
    raw = pd.concat([old[old.date < a] if len(old) else old, new], ignore_index=True)
    raw = raw.drop(columns=["discharge_m3s"], errors="ignore")
    raw = raw.merge(fetch_flow(raw.date.min(), yesterday), on=["date", "unit_id"], how="left")
    raw = raw.sort_values(["unit_id", "date"]).reset_index(drop=True)
    raw.to_csv(RAW_FILE, index=False, float_format="%.3f")

    fl = flood_days()
    past = {u: g.set_index("date").assign(v=1).v for u, g in fl.groupby("unit_id")}
    f = score(features_from_raw(raw[["date", "unit_id"] + RAW_COLS], past_floods=past))
    f = f.merge(raw[["date", "unit_id", "weather_source"]], on=["date", "unit_id"])
    f = f[f.date >= START].merge(fl, on=["date", "unit_id"], how="left")
    f["flood"] = f.flood_source.notna().astype(int)
    f = f.sort_values(["unit_id", "date"])
    f["flood_next_day"] = f.groupby("unit_id").flood.shift(-1).fillna(0).astype(int)
    us = unit_table()
    f["district"], f["state"] = f.unit_id.map(us.district), f.unit_id.map(us.state)
    keep = ["date", "unit_id", "district", "state", "region", "rain_mm", "rain_3d_mm", "rain_7d_mm", "rain_30d_mm",
            "rain_max_1h_mm", "catch_rain_mm", "catch_rain_7d_mm", "discharge_m3s", "discharge_ratio_to_median",
            "temp_mean_c", "rh_mean_pct", "wind_max_kmh", "p", "index", "level", "flood", "flood_next_day",
            "flood_source", "weather_source"]
    f[keep].to_csv(DAILY_FILE, index=False, float_format="%.4f")
    print(f"  {DAILY_FILE.name}: {f.date.min():%d %b %Y} to {f.date.max():%d %b %Y}, {len(f):,} district-days, "
          f"{int(f.flood.sum())} flood days, {int((f.weather_source != 'era5').sum())} awaiting ERA5")


# ============================================================================== 2. JKM relief centres
def _norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def update_jkm():
    html = requests.get(JKM_URL, headers=UA, timeout=20).text
    tables = [t for t in pd.read_html(io.StringIO(html)) if "DAERAH" in [str(c).upper() for c in t.columns]]
    if not tables:
        raise RuntimeError("JKM page layout changed: district table not found")
    t = tables[0]
    t.columns = [str(c).strip().lower() for c in t.columns]
    t = t[t.bencana.astype(str).str.upper() != "JUMLAH"]
    stamp = re.search(r"Dikemaskini pada ([^<]+?)\s*<", html)
    snap = pd.DataFrame({
        "date": today_myt(), "checked_at": pd.Timestamp.now(tz=TZ).strftime("%Y-%m-%d %H:%M"),
        "jkm_updated": stamp.group(1).strip() if stamp else "", "disaster": t.bencana.astype(str),
        "state": t.negeri.astype(str), "district": t.daerah.astype(str),
        "relief_centres": pd.to_numeric(t.pps, errors="coerce"), "families": pd.to_numeric(t.keluarga, errors="coerce"),
        "evacuees": pd.to_numeric(t.mangsa, errors="coerce")})
    kl = snap.state.map(_norm).str.contains("kuala lumpur")
    snap["unit_id"] = np.where(kl, "W03", snap.district.map(_norm).map(DISTRICT_IDS))
    old = pd.read_csv(JKM_FILE, parse_dates=["date"]) if JKM_FILE.exists() else pd.DataFrame()
    allr = pd.concat([old, snap], ignore_index=True)
    # keep the largest snapshot per date, disaster and district (the job runs twice a day)
    allr = (allr.sort_values("evacuees").drop_duplicates(["date", "disaster", "state", "district"], keep="last")
            .sort_values(["date", "state", "district"]))
    allr.to_csv(JKM_FILE, index=False)
    hit = snap[snap.unit_id.notna() & snap.disaster.str.lower().str.contains("banjir")]
    print(f"  JKM: {len(snap)} districts with open relief centres, {len(hit)} in the study area "
          f"({', '.join(hit.district) or 'none'}); JKM updated {snap.jkm_updated.iloc[0] if len(snap) else '?'}")


# ============================================================================== 2b. JPS river levels
def update_jps():
    """Log official JPS river levels: one row per study district per run (stations reporting, how many at Alert or
    above, the worst station), plus every station at Alert or above."""
    import official
    lv = official.river_levels()
    sm = official.river_summary(lv)
    us = unit_table()
    now = pd.Timestamp.now(tz=TZ)
    hi = lv[lv.status.isin(["Alert", "Warning", "Danger"])]
    detail = hi.groupby("unit_id").apply(
        lambda g: "; ".join(f"{r.station} {r.level_m:.2f} m ({r.status}, danger {r.danger_m:.2f} m)"
                            for _, r in g.iterrows()), include_groups=False)
    snap = sm.assign(date=f"{now:%Y-%m-%d}", checked_at=f"{now:%Y-%m-%d %H:%M}",
                     district=sm.unit_id.map(us.district), stations_at_alert_or_above=sm.unit_id.map(detail).fillna(""))
    cols = ["date", "checked_at", "unit_id", "district", "stations", "alert_or_above", "worst", "worst_station",
            "worst_level_m", "worst_danger_m", "stations_at_alert_or_above"]
    old = pd.read_csv(JPS_FILE) if JPS_FILE.exists() else pd.DataFrame(columns=cols)
    pd.concat([old, snap[cols]], ignore_index=True).to_csv(JPS_FILE, index=False)
    print(f"  JPS: {len(lv)} stations in the study districts; at Alert or above: "
          + (", ".join(f"{us.district[r.unit_id]} ({r.worst})" for _, r in sm[sm.alert_or_above > 0].iterrows())
             or "none"))


# ============================================================================== 3. news candidates
def match_district(title):
    t = re.sub(r"klang valley|lembah klang|greater kl", " ", title.lower())
    for u, places in NEWS_PLACES.items():
        if any(re.search(rf"\b{re.escape(p)}\b", t) for p in places):
            return u
    return None


def update_news(days=3):
    rows = []
    for q, hl in NEWS_QUERIES:
        p = {"q": f"{q} when:{days}d", "hl": "en-MY" if hl == "en" else "ms", "gl": "MY", "ceid": f"MY:{hl}"}
        root = None
        for attempt in range(3):                # Google answers rapid repeats with an HTML page: wait and retry
            try:
                r = requests.get("https://news.google.com/rss/search", params=p, headers=UA, timeout=25)
                root = ET.fromstring(r.content)
                break
            except Exception as e:
                err = e
                time.sleep(10 * (attempt + 1))
        if root is None:
            print(f"  news query '{q}' failed: {err}")
            continue
        for it in root.iter("item"):
            title = (it.findtext("title") or "").strip()
            src = (it.findtext("source") or "").strip()
            head = title.rsplit(" - ", 1)[0] if src and title.endswith(src) else title
            u = match_district(head)
            if not u or not IMPACT.search(head) or NOT_EVENT.search(head):
                continue
            pub = parsedate_to_datetime(it.findtext("pubDate")).astimezone(
                pd.Timestamp.now(tz=TZ).tzinfo) if it.findtext("pubDate") else None
            rows.append(dict(published=pub.strftime("%Y-%m-%d %H:%M") if pub else "", unit_id=u, headline=head,
                             outlet=src, link=it.findtext("link"), first_seen=f"{today_myt():%Y-%m-%d}",
                             status="unconfirmed"))
        time.sleep(4)
    new = pd.DataFrame(rows)
    old = pd.read_csv(NEWS_FILE) if NEWS_FILE.exists() else pd.DataFrame()
    allr = pd.concat([old, new], ignore_index=True)
    if allr.empty:
        print("  news: nothing found")
        return
    allr["key"] = allr.headline.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    allr = allr.drop_duplicates("key", keep="first").drop(columns="key")
    allr["district"] = allr.unit_id.map(unit_table().district)
    allr = allr.sort_values("published", ascending=False)
    allr.to_csv(NEWS_FILE, index=False)
    print(f"  news: {len(allr) - len(old)} new flood headlines naming a study district ({len(allr)} in total)")


def main():
    args = sys.argv[1:]
    days = next((int(a) for a in args if a.isdigit()), 3)          # e.g. "news 30" looks back 30 days
    # jkm is not in the default list: the JKM site does not answer cloud servers (run "python daily_update.py jkm"
    # from a Malaysian connection if needed)
    steps = [a for a in args if not a.isdigit()] or ["jps", "news", "weather"]
    failed = []
    for s in steps:
        print(f"[{s}]", flush=True)
        try:
            {"weather": update_weather, "jkm": update_jkm, "jps": update_jps,
             "news": lambda: update_news(days)}[s]()
        except Exception as e:                  # one failing source must not stop the others
            print(f"  FAILED: {e}")
            failed.append(s)
    (APP / "daily_update_status.json").write_text(json.dumps(
        {"last_run": pd.Timestamp.now(tz=TZ).strftime("%d %b %Y, %H:%M MYT"), "failed": failed}, indent=1))
    if len(failed) == len(steps):
        sys.exit(1)


if __name__ == "__main__":
    main()
