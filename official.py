"""
Official MetMalaysia information from the Malaysian government open-data API (api.data.gov.my, no key needed):
active weather warnings and 7-day district forecasts. Shown next to the model's risk, never mixed into it.
"""
import pandas as pd
import requests

API = "https://api.data.gov.my/weather"
STATES = ("kelantan", "terengganu", "selangor", "kuala lumpur")
# dataset district -> MetMalaysia forecast location name
FORECAST_NAME = {"Hulu Langat (Kajang)": "Hulu Langat", "Petaling (Shah Alam)": "Petaling",
                 "Kuala Langat (Banting)": "Kuala Langat"}
PHRASES = [("Ribut petir di kebanyakan tempat", "Thunderstorms in most places"),
           ("Ribut petir di beberapa tempat", "Thunderstorms in places"),
           ("Ribut petir di satu dua tempat", "Isolated thunderstorms"),
           ("Hujan di kebanyakan tempat", "Rain in most places"),
           ("Hujan di beberapa tempat", "Rain in places"),
           ("Hujan di satu dua tempat", "Isolated rain"),
           ("Hujan menyeluruh", "Widespread rain"), ("Hujan berterusan", "Continuous rain"),
           ("Tiada hujan", "No rain"), ("Ribut petir", "Thunderstorms"), ("Hujan", "Rain"),
           ("Berangin", "Windy"), ("Mendung", "Cloudy"), ("Cerah", "Fair")]


def to_english(text):
    t = str(text or "")
    for bm, en in PHRASES:
        if t.strip().lower() == bm.lower():
            return en
    for bm, en in PHRASES:                                   # longer phrases first, so partial matches are safe
        t = t.replace(bm, en)
    return t


def warnings():
    """Active MetMalaysia warnings that mention a study state, newest first."""
    js = requests.get(f"{API}/warning", params={"limit": 50}, timeout=20).json()
    now = pd.Timestamp.now(tz="Asia/Kuala_Lumpur").tz_localize(None)
    rows = []
    for w in js:
        text = f"{w.get('heading_en', '')} {w.get('text_en', '')}"
        valid_to = pd.to_datetime(w.get("valid_to"), errors="coerce")
        if pd.notna(valid_to) and valid_to < now:
            continue
        if not any(s in text.lower() for s in STATES):
            continue
        issue = w.get("warning_issue") or {}
        rows.append(dict(title=issue.get("title_en") or w.get("heading_en", "Warning"),
                         issued=pd.to_datetime(issue.get("issued"), errors="coerce"),
                         valid_from=pd.to_datetime(w.get("valid_from"), errors="coerce"), valid_to=valid_to,
                         heading=w.get("heading_en", ""), text=w.get("text_en", "")))
    return pd.DataFrame(rows).sort_values("issued", ascending=False) if rows else pd.DataFrame()


def forecasts_all(districts):
    """Forecasts for many districts from one request (about 1 s): {district: DataFrame}."""
    js = requests.get(f"{API}/forecast", params={"limit": 5000}, timeout=30).json()
    return {d: _shape(js, FORECAST_NAME.get(d, d)) for d in districts}


def _shape(js, name):
    rows = [dict(date=pd.to_datetime(f["date"]), summary=to_english(f.get("summary_forecast")),
                 when=WHEN.get(str(f.get("summary_when", "")).strip().lower(), ""),
                 tmin=f.get("min_temp"), tmax=f.get("max_temp"),
                 is_district=str(f.get("location", {}).get("location_id", "")).startswith("Ds"))
            for f in js if f.get("location", {}).get("location_name", "").lower() == name.lower()]
    if not rows:
        return pd.DataFrame()
    today = pd.Timestamp.now(tz="Asia/Kuala_Lumpur").normalize().tz_localize(None)
    f = pd.DataFrame(rows).sort_values(["date", "is_district"]).drop_duplicates("date", keep="last")
    return f[f.date >= today].reset_index(drop=True)


def forecast(district):
    """MetMalaysia daily forecast for one study district (English summary, min and max temperature)."""
    name = FORECAST_NAME.get(district, district)
    js = requests.get(f"{API}/forecast", timeout=20,
                      params={"contains": f"{name}@location__location_name", "limit": 20}).json()
    rows = [dict(date=pd.to_datetime(f["date"]), summary=to_english(f.get("summary_forecast")),
                 when=WHEN.get(str(f.get("summary_when", "")).strip().lower(), ""),
                 tmin=f.get("min_temp"), tmax=f.get("max_temp"),
                 is_district=str(f.get("location", {}).get("location_id", "")).startswith("Ds"))
            for f in js if f.get("location", {}).get("location_name", "").lower() == name.lower()]
    if not rows:
        return pd.DataFrame()
    today = pd.Timestamp.now(tz="Asia/Kuala_Lumpur").normalize().tz_localize(None)
    # each place has a district forecast (Ds...) and a town forecast (Tn...): prefer the district one
    f = pd.DataFrame(rows).sort_values(["date", "is_district"]).drop_duplicates("date", keep="last")
    return f[f.date >= today].reset_index(drop=True)


JPS_URL = "https://publicinfobanjir.water.gov.my/aras-air/data-paras-air/aras-air-data/"
JPS_STATES = ("KEL", "TRG", "SEL", "WLH")
# JPS district name -> study district id (stations in other districts are dropped)
JPS_DISTRICTS = {"kota bharu": "K01", "pasir mas": "K02", "tanah merah": "K03", "machang": "K04", "kuala krai": "K05",
                 "gua musang": "K06", "kuala terengganu": "T01", "hulu terengganu": "T02", "dungun": "T03",
                 "besut": "T04", "klang": "W01", "petaling": "W02", "kuala lumpur": "W03", "gombak (wpkl)": "W03",
                 "gombak": "W04", "hulu langat": "L01", "sepang": "L02", "kuala langat": "L03"}
RIVER_LEVELS = ["Normal", "Alert", "Warning", "Danger"]


def river_levels(max_age_hours=24):
    """Current JPS Public Infobanjir river water levels for stations in the 17 study districts, with each station's
    official Normal / Alert / Warning / Danger thresholds. Stations with no reading in the last day, or a reading of
    0, are kept but marked 'No recent data'."""
    import io
    frames = []
    for s in JPS_STATES:
        html = requests.get(JPS_URL, params={"state": s, "district": "ALL", "station": "ALL", "lang": "en"},
                            headers={"User-Agent": "Mozilla/5.0 (flood-research-dashboard)"}, timeout=30).text
        t = pd.read_html(io.StringIO(html))[0]
        t.columns = ["no", "station_id", "station", "jps_district", "basin", "river", "updated", "level_m",
                     "normal_m", "alert_m", "warning_m", "danger_m"]
        frames.append(t.assign(state_code=s))
    t = pd.concat(frames, ignore_index=True)
    t["unit_id"] = t.jps_district.astype(str).str.strip().str.lower().map(JPS_DISTRICTS)
    t = t[t.unit_id.notna()].copy()
    for c in ("level_m", "normal_m", "alert_m", "warning_m", "danger_m"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    t["updated"] = pd.to_datetime(t.updated, dayfirst=True, errors="coerce")
    now = pd.Timestamp.now(tz="Asia/Kuala_Lumpur").tz_localize(None)
    ok = t.level_m.gt(0) & t.updated.notna() & (now - t.updated <= pd.Timedelta(hours=max_age_hours))
    status = pd.Series("Normal", index=t.index)
    for name, col in (("Alert", "alert_m"), ("Warning", "warning_m"), ("Danger", "danger_m")):
        status[t.level_m >= t[col]] = name
    t["status"] = status.where(ok, "No recent data")
    t["to_danger_m"] = (t.danger_m - t.level_m).where(ok).round(2)
    return t.drop(columns=["no"]).reset_index(drop=True)


def river_summary(levels):
    """One row per study district: stations reporting, how many are at Alert or above, and the worst level."""
    rank = {s: i for i, s in enumerate(RIVER_LEVELS)}
    ok = levels[levels.status != "No recent data"]
    g = ok.groupby("unit_id")
    out = pd.DataFrame({"stations": g.size(), "alert_or_above": g.status.apply(lambda s: int((s != "Normal").sum())),
                        "worst": g.status.apply(lambda s: max(s, key=rank.get))})
    top = ok.assign(r=ok.status.map(rank)).sort_values(["r", "to_danger_m"], ascending=[False, True]) \
        .drop_duplicates("unit_id").set_index("unit_id")
    out["worst_station"] = top.station
    out["worst_level_m"], out["worst_danger_m"] = top.level_m, top.danger_m
    return out.reset_index()


WHEN = {"sepanjang hari": "all day", "petang dan malam": "afternoon and night", "pagi dan petang": "morning and afternoon",
        "pagi": "morning", "petang": "afternoon", "malam": "night", "tiada": "", "pagi dan malam": "morning and night"}


# ------------------------------------------------------------------------------ warnings by district
# study district id -> (state, the district name MetMalaysia uses in its warning text)
WARN_PLACES = {"K01": ("Kelantan", "Kota Bharu"), "K02": ("Kelantan", "Pasir Mas"), "K03": ("Kelantan", "Tanah Merah"),
               "K04": ("Kelantan", "Machang"), "K05": ("Kelantan", "Kuala Krai"), "K06": ("Kelantan", "Gua Musang"),
               "T01": ("Terengganu", "Kuala Terengganu"), "T02": ("Terengganu", "Hulu Terengganu"),
               "T03": ("Terengganu", "Dungun"), "T04": ("Terengganu", "Besut"), "W01": ("Selangor", "Klang"),
               "W02": ("Selangor", "Petaling"), "W03": ("Kuala Lumpur", "Kuala Lumpur"), "W04": ("Selangor", "Gombak"),
               "L01": ("Selangor", "Hulu Langat"), "L02": ("Selangor", "Sepang"), "L03": ("Selangor", "Kuala Langat")}


def _state_part(text, state):
    """The part of a warning that covers one state: None if the state is not named, '' if the whole state is
    covered, otherwise the district list in brackets after the state's name."""
    import re
    m = re.search(rf"{re.escape(state)}\s*(\(([^)]*)\))?", text, flags=re.I)
    if not m:
        return None
    return m.group(2) or ""


def warned_units(warn):
    """{unit_id: [warning titles]} for land warnings (thunderstorms, heavy or continuous rain) that name a study
    district or its whole state. Sea warnings are skipped."""
    out = {}
    if warn is None or len(warn) == 0:
        return out
    for _, w in warn.iterrows():
        if "sea" in str(w.title).lower():
            continue
        text = f"{w.heading} {w.text}"
        for u, (state, name) in WARN_PLACES.items():
            part = _state_part(text, state)
            if part is None:
                continue
            if state == "Kuala Lumpur" or part == "" or name.lower() in part.lower():
                out.setdefault(u, []).append(str(w.title))
    return out
