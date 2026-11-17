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


WHEN = {"sepanjang hari": "all day", "petang dan malam": "afternoon and night", "pagi dan petang": "morning and afternoon",
        "pagi": "morning", "petang": "afternoon", "malam": "night", "tiada": "", "pagi dan malam": "morning and night"}
