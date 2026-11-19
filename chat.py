"""
Flood assistant: a Gemini chat that answers questions about Malaysian floods using only this project's data.

Grounding, not training: each request carries a summary of the project's data (district profiles, flood events,
model results, and the live outlook when available), and Gemini can call the lookup functions below to read
exact rows from the same dataset the dashboard uses. Nothing is fetched from the public web.

Setup: put GEMINI_API_KEY (and optionally GEMINI_MODEL) in .streamlit/secrets.toml locally, or in
App settings -> Secrets on Streamlit Community Cloud.
"""
import itertools
import logging
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

DEFAULT_MODEL = "gemini-3.1-flash-lite"     # ~2 s to first words on 19 Nov 2026 (3.5-flash-lite ~6.5 s, full Flash
                                            # models timed out or were overloaded): see scripts/time_models.py
MAX_QUESTIONS = 30          # per visitor session, protects the API key's quota
HISTORY_TURNS = 10          # messages of history sent with each question
logging.getLogger("google_genai").setLevel(logging.ERROR)   # hides "non-text parts" notes during lookups
BOT_AVATAR = str(Path(__file__).resolve().parent / "assets" / "icon.png")
USER_AVATAR = ":material/person:"

SYSTEM = """You are the assistant for the Flood Risk Outlook dashboard, a research project that predicts next-day
flood risk for 17 districts in Kelantan, Terengganu and the Klang Valley (Selangor and Kuala Lumpur), Malaysia.

Rules:
- Only answer questions about floods in Malaysia, the 17 study districts, rainfall and rivers there, and this
  dashboard, its data, model and results. Politely decline anything else in one sentence.
- Use only the PROJECT DATA below and the lookup tools. Never invent numbers, dates, events or sources. If the data
  does not cover something, say so plainly.
- Use the tools for any question about a specific date, period or district-day value.
- When you quote rainfall amounts for a major flood, add one short note that the dataset's rainfall (reanalysis and
  satellite averages over the district) is lower than what rain gauges recorded at the storm centre.
- The model was trained and tested on 2010-2024. From 1 Jan 2025 to yesterday there is DAILY DATA (observed rain,
  river flow and the same model's risk, updated twice a day), available through district_daily and risk_on_date.
- For floods in 2025 and 2026 (including 'this month', 'recently' or 'now'), use, in this order: RECENT FLOOD
  REPORTS (reviewed, with sources; or the recent_flood_reports tool), then LATEST NEWS and UNCONFIRMED FLOOD NEWS
  (say they are news reports, not verified). For river conditions now, use JPS RIVER LEVELS NOW (official water
  levels). For 'now', 'today' or 'this week', combine JPS levels, MetMalaysia warnings and the latest news. Give the date, district and source. If nothing matches, say no
  flood report was found for that district and period in the project's lists (not that no flood happened), then
  add the LIVE OUTLOOK, MetMalaysia warnings and forecast. None of the 2025-26 data was used to train the model.
- Always use the TODAY line for dates; never assume the current date is in 2024.
- Risk index: 0-100, where 50 is the model's alarm point. Normal under 25, Alert 25-50, Warning 50-75, Danger 75+.
  These are model levels, not official JPS river levels.
- This is a research prototype, not an official warning. For safety or evacuation questions, tell the user to
  follow JPS Public Infobanjir (publicinfobanjir.water.gov.my), MetMalaysia and NADMA.
- Reply in the user's language (English or Bahasa Melayu). Be short and clear: a few sentences or a short list.
"""


def api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:                                   # no secrets file at all
        key = None
    return key or os.environ.get("GEMINI_API_KEY")


def _setting(name, default=None):
    try:
        return st.secrets.get(name, os.environ.get(name, default))
    except Exception:
        return os.environ.get(name, default)


def model_candidates():
    """The configured model first, then current Flash models; the first one the key can use is kept."""
    names = [_setting("GEMINI_MODEL"), DEFAULT_MODEL, "gemini-3.5-flash-lite", "gemini-3.6-flash",
             "gemini-3.5-flash"]                                                  # then discovered from the API
    return list(dict.fromkeys(n for n in names if n))


def routes():
    """Which Google service to send the key to. A key can belong to the Gemini API (AI Studio, 'AIza…' or newer
    'AQ.…' keys) or to Vertex AI (Google Cloud), so the Gemini API is tried first and Vertex AI second.
    GEMINI_USE_VERTEX = true / false in secrets forces one of them."""
    force = str(_setting("GEMINI_USE_VERTEX", "")).lower()
    if force in ("1", "true", "yes"):
        return [True]
    if force in ("0", "false", "no"):
        return [False]
    return [False, True]


_CLIENTS = {}               # kept alive: a genai.Client closes its connection when it is garbage-collected


def make_client(vertex):
    from google import genai
    from google.genai import types
    k = (api_key(), vertex)
    if k not in _CLIENTS:
        timeout = types.HttpOptions(timeout=25_000)              # ms: give up and try another model instead
        _CLIENTS[k] = (genai.Client(vertexai=True, api_key=k[0], http_options=timeout) if vertex
                       else genai.Client(api_key=k[0], http_options=timeout))
    return _CLIENTS[k]


def _not_found(e):
    s = str(e)
    return "NOT_FOUND" in s or "404" in s or "is not found" in s or "not supported" in s


def _overloaded(e):
    """The model can't answer right now: busy (503), over the free per-minute quota (429) or too slow (504)."""
    s = str(e)
    return any(c in s for c in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "high demand")) or _slow(e)


def _slow(e):
    s = str(e)
    return "504" in s or "DEADLINE_EXCEEDED" in s or "timed out" in s.lower() or "timeout" in s.lower()


def _refused(e):
    """The service refused the key itself (wrong service for this key, or the API is off for its project)."""
    s = str(e)
    return any(c in s for c in ("PERMISSION_DENIED", "403", "API_KEY_INVALID", "API key not valid",
                                "UNAUTHENTICATED", "401", "API_KEY_SERVICE_BLOCKED"))


_WORKING = {}               # api key -> (use_vertex, model) that answered last time


# ------------------------------------------------------------------------------ project data as text
def build_context(pred, t, cfg, live=None, labels=None, official_info=None):
    now = pd.Timestamp.now(tz="Asia/Kuala_Lumpur")
    lines = [f"TODAY: {now:%A %d %B %Y}, {now:%H:%M} Malaysia time. 'This month' means {now:%B %Y}.", "",
             "PROJECT DATA", "",
             "Scope: 17 districts, daily, 2010-01-01 to 2024-12-31 (93,143 district-days). Target: a verified flood "
             "report in the district on the next day. Features: rainfall (ERA5 reanalysis), upstream catchment rain, "
             "river flow (GloFAS), temperature, humidity, wind, terrain, season and recent flood history. Labels: "
             f"{int(pred.flood.sum())} verified flood days from {t['flood_events'].event_id.nunique()} events, each "
             "with a cited news or official source.",
             "Testing: each block of years (2010-17, 2018-21, 2022, 2023, 2024) was predicted by a model trained "
             "without it; the Dec 2014 Kelantan and Dec 2021 Klang Valley floods were held out entirely.",
             "Limits: reanalysis rain underestimates extreme storms (10-30% of gauge totals in Dec 2014 and Dec 2021); "
             "river flow is modelled, not JPS water level; flood records are thinner before 2017; west-coast flash "
             "floods are hard to predict from daily data.", ""]

    us = t["unit_static"].set_index("unit_id")
    yearly = pred.assign(year=pred.date.dt.year).groupby(["unit_id", "year"]).flood.sum()
    rain = pred.groupby("unit_id").rain_mm.mean() * 365.25
    lines.append("DISTRICTS (state, coast, verified flood days 2010-2024 with the years they occurred, average "
                 "yearly rain, people per km2, upstream catchment km2):")
    for u, r in us.iterrows():
        yrs = yearly.loc[u]
        yrs = ", ".join(f"{y}: {int(n)}" for y, n in yrs[yrs > 0].items()) or "none recorded"
        state = pred.loc[pred.unit_id == u, "state"].iloc[0]
        coast = "east" if r.region == "east_coast" else "west"
        lines.append(f"- {r.district} ({state}, {coast} coast): {int(yearly.loc[u].sum())} flood days ({yrs}); "
                     f"rain {rain[u]:.0f} mm/yr; {r.pop_density_km2:.0f} people/km2; catchment {r.catchment_area_km2:.0f} km2")

    total = yearly.groupby(level=0).sum().sort_values(ascending=False)
    lines.append("DISTRICTS RANKED BY VERIFIED FLOOD DAYS (use this order): " + ", ".join(
        f"{i}. {us.loc[u, 'district']} {int(n)}" for i, (u, n) in enumerate(total.items(), 1)))
    lines += ["", "FLOOD EVENTS (event id: dates; districts):"]
    ev = t["flood_events"]
    days = pred[pred.flood == 1].groupby(["district"]).date.apply(set)
    for eid, g in ev.groupby("event_id", sort=False):
        parts = []
        for _, r in g.iterrows():                          # flood days per district, counted from the dataset
            window = set(pd.date_range(r.start_date, r.end_date))
            n = len(window & days.get(r.district, set()))
            span = r.start_date if r.start_date == r.end_date else f"{r.start_date} to {r.end_date}"
            parts.append(f"{r.district} {n} day{'s' * (n != 1)} ({span})")
        lines.append(f"- {eid}: " + "; ".join(parts))

    m = pred.assign(month=pred.date.dt.month).groupby(["region", "month"]).flood.sum()
    for reg in ("east_coast", "west_coast"):
        lines.append(f"Flood days by month, {reg.replace('_', ' ')}: " +
                     ", ".join(f"{pd.Timestamp(2000, k, 1):%b} {int(v)}" for k, v in m.loc[reg].items()))

    names = {"xgboost": "XGBoost", "random_forest": "Random Forest", "rain_threshold": "rainfall rule",
             "climatology": "seasonal average"}
    cv = t["cv_metrics"][t["cv_metrics"].fold.astype(str) == "pooled"]
    lines += ["", "MODEL RESULTS (year-block cross-validation, flood class):"]
    for _, r in cv[cv.region != "all"].iterrows():
        lines.append(f"- {names[r.model]}, {r.region.replace('_', ' ')}: precision {r.precision:.2f}, recall "
                     f"{r.recall:.2f}, F1 {r.f1:.2f}, events caught {int(r.events_detected)} of {int(r.events)}")
    gm = t["generalisation_metrics"]
    rs = gm[(gm.scheme == "random_split") & (gm.model == "xgboost") & (gm.region == "all")].f1.iloc[0]
    lines.append(f"- XGBoost F1 with a random 80/20 split: {rs:.2f} vs {cv[(cv.model == 'xgboost') & (cv.region == 'all')].f1.iloc[0]:.2f} "
                 "on unseen years (random splits overstate skill).")
    for _, r in gm[gm.scheme.str.startswith("train_")].iterrows():
        lines.append(f"- {r.scheme.replace('_', ' ')}: F1 {r.f1:.2f} (the model does not transfer between coasts)")
    be, bm = t["backtest_events"], t["backtest_metrics"]
    for split, reg, label in [("backtest_2014_kelantan", "east_coast", "Dec 2014 Kelantan flood"),
                              ("backtest_2021_klang", "west_coast", "Dec 2021 Klang Valley flood")]:
        e = be[(be.scheme == split) & (be.model == "xgboost") & (be.region == reg)]
        b = bm[(bm.scheme == split) & (bm.model == "xgboost") & (bm.region == reg)].iloc[0]
        lines.append(f"- {label}: XGBoost caught {int(e.detected.sum())} of {len(e)} flooded districts, recall "
                     f"{b.recall:.2f}, precision {b.precision:.2f}; alarms came after the first reported flood day.")
    imp = t["feature_importance"].head(8)
    lines.append("- Most important inputs, in order: " + ", ".join((labels or {}).get(f, f.replace("_", " "))
                                                                  for f in imp.feature))
    lines.append("- Population density and distance to river were tested and left out (they did not help).")

    sig = t.get("significance")
    if sig is not None and not sig.empty:
        lines += ["", "STATISTICAL TESTS (95% bootstrap ranges over district-years, east coast):"]
        for _, r in sig[sig.region == "east_coast"].iterrows():
            extra = (f"; XGBoost minus this F1 {r.xgb_minus_model_f1:+.2f} (range {r.diff_lo:+.2f} to {r.diff_hi:+.2f}, "
                     f"one-sided p {r.p_value_f1:.3f})" if r.model != "xgboost" else "")
            lines.append(f"- {names[r.model]}: F1 {r.f1:.2f} (range {r.f1_lo:.2f}-{r.f1_hi:.2f}){extra}")
        e = sig[(sig.region == "east_coast") & (sig.model != "xgboost")].set_index("model")
        verdict = lambda p: ("significantly better than" if p < 0.05 else
                             "borderline better than" if p < 0.10 else "not significantly different from")
        lines.append("- In F1 at the alarm threshold, XGBoost is " + "; ".join(
            f"{verdict(r.p_value_f1)} {names[m]} (p {r.p_value_f1:.3f})" for m, r in e.iterrows()) + ".")
        lines.append("- In ranking flood days (PR-AUC), XGBoost is " + "; ".join(
            f"{verdict(r.p_value_pr_auc)} {names[m]} (p {r.p_value_pr_auc:.3f})" for m, r in e.iterrows()) + ".")
        lines.append("- On the west coast no method is reliably better; all score below 0.05 F1.")
        lines.append("- Calibration: raw probabilities are overconfident; isotonic calibration (fitted on out-of-fold "
                     "predictions) is used for the 'chance of flood' shown on the maps.")
    ew = t.get("early_warning")
    if ew is not None and not ew.empty:
        e = ew[(ew.scope.str.startswith("Training")) & (ew.region == "east_coast")]
        for _, r in e.iterrows():
            lines.append(f"- Early warning, {r.model}: {int(r.warned_before_onset)} of {int(r.events)} east-coast events "
                         f"warned before the first reported flood day (about {r.mean_lead_days:.1f} days ahead).")
    if "notes" in t["flood_events"]:
        n = int(t["flood_events"].notes.fillna("").str.contains("Nov 2026 label review").sum())
        if n:
            lines.append(f"- Label review (Nov 2026): {n} west-coast district flood records added from dated news and "
                         "official reports; unconfirmed suspected periods stay excluded from training.")

    rec = t.get("recent_flood_reports")
    if rec is not None and not rec.empty:
        lines += ["", "RECENT FLOOD REPORTS 2025-2026 (dated news and official reports, newest first; not used to "
                      "train the model; days between listed report dates are not confirmed):"]
        for _, r in rec.sort_values(["start_date", "district"], ascending=[False, True]).iterrows():
            dates = str(r.report_dates).replace(";", ", ")
            lines.append(f"- {r.district}: reported flooded on {dates} ({r.notes}). Source: {r.source}")
        last = pd.to_datetime(rec.end_date).max()
        lines.append(f"- Reports collected up to {last:%d %b %Y}. Districts with no 2025-2026 report in this list: "
                     + (", ".join(sorted(set(pred.district) - set(rec.district))) or "none") + ".")

    daily = t.get("daily")
    if daily is not None and not daily.empty:
        a, z = daily.date.min(), daily.date.max()
        st_ = t.get("daily_status") or {}
        lines += ["", f"DAILY DATA SINCE 2025 (observed rain and river flow scored by the same model, not retrained; "
                      f"{a:%d %b %Y} to {z:%d %b %Y}, updated twice a day, last update {st_.get('last_run', 'unknown')}). "
                      "Use district_daily and risk_on_date for these dates too. Last 7 days by district "
                      "(7-day rain, highest risk index, flood days):"]
        w = daily[daily.date > z - pd.Timedelta(days=7)]
        for d, g in w.groupby("district"):
            lines.append(f"- {d}: {g.rain_mm.sum():.0f} mm, risk up to {g['index'].max():.0f}, "
                         f"{int(g.flood.sum())} flood day(s)")
    names_by_id = pred.drop_duplicates("unit_id").set_index("unit_id").district
    rv = (official_info or {}).get("rivers")
    if rv is not None:
        lv, sm, when = rv
        lines += ["", f"JPS RIVER LEVELS NOW (official, JPS Public Infobanjir, checked {when}; levels use JPS "
                      "thresholds Normal/Alert/Warning/Danger and are separate from the model's risk index):"]
        for _, r in sm.iterrows():
            lines.append(f"- {names_by_id.get(r.unit_id, r.unit_id)}: {int(r.stations)} stations, "
                         f"{int(r.alert_or_above)} at Alert or above, highest {r.worst} "
                         f"({r.worst_station} {r.worst_level_m:.2f} m, danger level {r.worst_danger_m:.2f} m)")
    feed = (official_info or {}).get("news")
    if feed is not None and len(feed):
        lines += ["", "LATEST NEWS, LAST 2 DAYS (live headlines on floods, flash floods and heavy rain from Malaysian "
                      "outlets via Google News; not verified by this project, so say 'news reports say' and name the "
                      "outlet and time):"]
        for _, r in feed.head(30).iterrows():
            place = names_by_id.get(r.unit_id, "") if isinstance(r.unit_id, str) else (r.state or "")
            lines.append(f"- {r.published:%d %b %H:%M} [{r.kind}] {place}: {r.headline} ({r.outlet})")
    jps = t.get("jps_river_status")
    if jps is not None and not jps.empty:
        h = jps[jps.alert_or_above > 0]
        lines += ["", f"JPS HIGH RIVER LEVEL LOG (twice a day since {jps.date.min()}; Alert or above only):"]
        lines += [f"- {r.checked_at} {r.district}: {r.worst}; {r.stations_at_alert_or_above}"
                  for _, r in h.sort_values("checked_at", ascending=False).head(30).iterrows()] or ["- none logged"]
    news = t.get("flood_news_candidates")
    if news is not None and not news.empty:
        recent_n = news[pd.to_datetime(news.published) >= pd.Timestamp.now() - pd.Timedelta(days=21)]
        if len(recent_n):
            lines += ["", "UNCONFIRMED FLOOD NEWS, LAST 3 WEEKS (headlines collected automatically; not yet reviewed, "
                          "so say 'news reports suggest' and name the outlet):"]
            for _, r in recent_n.head(25).iterrows():
                lines.append(f"- {str(r.published)[:10]} {r.district}: {r.headline} ({r.outlet})")

    if official_info:
        warn, fc = official_info.get("warnings"), official_info.get("forecasts") or {}
        lines += ["", "METMALAYSIA WARNINGS NOW (official, data.gov.my):"]
        if warn is None:
            lines.append("- Not available right now (service unreachable).")
        elif len(warn) == 0:
            lines.append("- No active warnings for Kelantan, Terengganu, Selangor or Kuala Lumpur.")
        else:
            for _, w in warn.iterrows():
                lines.append(f"- {w.title} (issued {w.issued:%d %b %H:%M}, valid to {w.valid_to:%d %b %H:%M}): "
                             f"{' '.join(str(w.text).split())[:400]}")
        if fc:
            lines += ["", "METMALAYSIA 7-DAY FORECAST BY DISTRICT (official):"]
            for d, f in fc.items():
                if f is not None and len(f):
                    lines.append(f"- {d}: " + "; ".join(f"{r.date:%a %d %b} {r.summary} {r.tmin}-{r.tmax}C"
                                                      for _, r in f.head(7).iterrows()))

    if live is not None:
        today = live.attrs.get("today") if hasattr(live, "attrs") else None
        cur = live[live.date == live.date.max() - pd.Timedelta(days=2)] if today is None else live[live.date == today]
        lines += ["", f"LIVE OUTLOOK (risk for {(cur.date.iloc[0] + pd.Timedelta(days=1)):%d %b %Y}, from weather "
                      "forecasts):"]
        for _, r in cur.sort_values("index", ascending=False).iterrows():
            lines.append(f"- {r.district}: {r.level}, index {int(r['index'])}, 7-day rain {r.rain_7d_mm:.0f} mm, "
                         f"river flow {r.discharge_ratio_to_median:.1f}x normal")
    return "\n".join(lines)


# ------------------------------------------------------------------------------ lookup tools
def make_tools(pred, events, recent=None):
    names = sorted(pred.district.unique())

    def _district(name):
        n = name.lower().strip()
        for d in names:
            if n == d.lower() or n in d.lower() or d.lower().split(" (")[0] in n:
                return d
        return None

    last = pred.date.max()
    span = f"2010-01-01 to {last:%Y-%m-%d}"

    def district_daily(district: str, start_date: str, end_date: str) -> dict:
        """Daily data for one study district between two dates (YYYY-MM-DD, at most 92 days, from 2010 up to
        yesterday): rain (mm), 7-day rain (mm), river flow (m3/s), river flow vs normal, whether a flood was
        reported that day, and the model's next-day risk index and level. From 2025 the data is observed weather
        updated twice a day, and flood days come from dated reports and JKM relief centres."""
        d = _district(district)
        if d is None:
            return {"error": f"Unknown district. Choose one of: {', '.join(names)}"}
        a, z = pd.Timestamp(start_date), pd.Timestamp(end_date)
        if (z - a).days > 92:
            z = a + pd.Timedelta(days=92)
        s = pred[(pred.district == d) & pred.date.between(a, z)]
        if s.empty:
            return {"error": f"No data for that period (daily data covers {span})."}
        return {"district": d, "rows": [
            {"date": f"{r.date:%Y-%m-%d}", "rain_mm": round(r.rain_mm, 1), "rain_7d_mm": round(r.rain_7d_mm, 1),
             "river_flow_m3s": round(r.discharge_m3s, 1), "flow_vs_normal": round(r.discharge_ratio_to_median, 2),
             "flood_reported": int(r.flood), "risk_index_for_next_day": int(r["index"]), "risk_level": r.level}
            for _, r in s.iterrows()]}

    def risk_on_date(date: str) -> dict:
        """The model's risk for all 17 districts on one date (YYYY-MM-DD, from 2010 up to yesterday): risk index and
        level for the next day, rain, 7-day rain, and whether a flood was actually reported the next day."""
        s = pred[pred.date == pd.Timestamp(date)]
        if s.empty:
            return {"error": f"No data for that date (daily data covers {span}; use the LIVE OUTLOOK for today)."}
        return {"date": date, "districts": [
            {"district": r.district, "risk_index": int(r["index"]), "risk_level": r.level, "rain_mm": round(r.rain_mm, 1),
             "rain_7d_mm": round(r.rain_7d_mm, 1), "flood_reported_next_day": int(r.flood_next_day == 1)}
            for _, r in s.sort_values("index", ascending=False).iterrows()]}

    def flood_records(district: str = "", year: int = 0) -> dict:
        """Verified flood records (dates, district, source) from the project's flood list, optionally filtered by
        district name and/or year. Use year 0 for all years."""
        e = events
        if district:
            d = _district(district)
            if d is None:
                return {"error": f"Unknown district. Choose one of: {', '.join(names)}"}
            e = e[e.district == d]
        if year:
            e = e[e.start_date.str.startswith(str(year)) | e.end_date.str.startswith(str(year))]
        return {"records": [{"event": r.event_id, "district": r.district, "from": r.start_date, "to": r.end_date,
                             "source": str(r.source)[:120]} for _, r in e.head(60).iterrows()]}

    def recent_flood_reports(district: str = "", year: int = 0, month: int = 0) -> dict:
        """Flood reports for 2025 and 2026 (dated news and official reports, not used for model training),
        optionally filtered by district name, year and month (1-12). Use 0 for all."""
        e = recent if recent is not None else pd.DataFrame()
        if e.empty:
            return {"records": [], "note": "No 2025-2026 reports are loaded."}
        if district:
            d = _district(district)
            if d is None:
                return {"error": f"Unknown district. Choose one of: {', '.join(names)}"}
            e = e[e.district == d]
        if year or month:
            def hit(r):
                return any((not year or x.year == year) and (not month or x.month == month)
                           for x in pd.to_datetime(str(r.report_dates).split(";")))
            e = e[e.apply(hit, axis=1)] if len(e) else e
        return {"records": [{"district": r.district, "report_dates": str(r.report_dates).replace(";", ", "),
                             "what": r.notes, "source": str(r.source)[:160], "url": r.source_url}
                            for _, r in e.iterrows()],
                "note": "Not finding a report means none is in the project's list, not that no flood happened."}

    return [district_daily, risk_on_date, flood_records, recent_flood_reports]


# ------------------------------------------------------------------------------ Gemini call
def _suggested_model(e):
    """Google's 'no longer available' errors name the replacement model ('...use models/gemini-x-flash...')."""
    m = re.search(r"use (?:models/)?(gemini[\w.\-]*)", str(e))
    return m.group(1).rstrip(".") if m else None


def discover_models(client):
    """Flash text models this key can call, newest stable first (previews and lite versions last)."""
    try:
        listed = list(client.models.list())
    except Exception:
        return []
    names = set()
    for md in listed:
        n = (md.name or "").split("/")[-1]
        acts = md.supported_actions or []
        if acts and "generateContent" not in acts:
            continue
        if "flash" in n and not any(x in n for x in ("image", "tts", "audio", "live", "embed", "native")):
            names.add(n)

    def rank(n):
        v = re.search(r"(\d+(?:\.\d+)?)", n)
        return ("preview" in n or "exp" in n, "lite" in n, -(float(v.group(1)) if v else 0), n)
    return sorted(names, key=rank)


def ask(question, history, context, tools):
    """Whole answer as one string (used by tests and scripts; the panel streams with ask_stream)."""
    return "".join(ask_stream(question, history, context, tools)).strip() or \
        "Sorry, I couldn't produce an answer. Please rephrase the question."


def ask_stream(question, history, context, tools):
    """Yield the answer in pieces as Gemini writes it. Models are tried in turn until one starts answering;
    once the first words arrive, the rest streams from that model."""
    from google.genai import types

    contents = [types.Content(role="user" if m["role"] == "user" else "model", parts=[types.Part(text=m["text"])])
                for m in history[-HISTORY_TURNS:]]
    contents.append(types.Content(role="user", parts=[types.Part(text=question)]))
    # no thinking_config: forcing a low thinking level made gemini-3.8-flash hang until a 504
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM + "\n\n" + context, tools=tools, temperature=0.2, max_output_tokens=1200,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=4))

    def start(client, m):
        """Open the stream and wait for the first words (lookups run before them); errors surface here."""
        it = iter(client.models.generate_content_stream(model=m, contents=contents, config=config))
        for chunk in it:
            if chunk.text:
                return chunk.text, it
        return "", it

    key = api_key()
    order = routes()
    if key in _WORKING:                                     # last working service first
        order = [_WORKING[key][0]] + [v for v in order if v != _WORKING[key][0]]
    refused, missing, busy, busy_tries = {}, None, None, 0
    for vertex in order:
        client = make_client(vertex)
        queue = ([_WORKING[key][1]] if key in _WORKING and _WORKING[key][0] == vertex else []) + model_candidates()
        tried, discovered = set(), False
        while queue:
            m = queue.pop(0)
            if m in tried:
                continue
            tried.add(m)
            try:
                first, rest = start(client, m)
            except Exception as e:
                if _refused(e):                             # this service refuses the key: try the other one
                    refused[vertex] = e
                    break
                if _overloaded(e):                          # busy, over quota or too slow: try another model
                    busy = e
                    if _slow(e):
                        busy_tries += 1
                        if busy_tries >= 2:                 # never wait through more than two timeouts
                            raise
                elif _not_found(e):                         # model retired or not offered: try the next one
                    missing = e
                    hint = _suggested_model(e)
                    if hint and hint not in tried:
                        queue.insert(0, hint)
                else:
                    raise
                if not queue and not discovered:            # ask the service which models this key can use
                    discovered = True
                    queue += [x for x in discover_models(client) if x not in tried]
                continue
            _WORKING[key] = (vertex, m)
            if first:
                yield first
            for chunk in rest:
                if chunk.text:
                    yield chunk.text
            return
    if busy is not None:                                    # the models it found were all busy
        raise busy
    if missing is None:                                     # every service refused the key
        raise RuntimeError("PERMISSION_DENIED " + " | ".join(
            f"{'Vertex AI' if v else 'Gemini API'}: {str(e)[:160]}" for v, e in refused.items()))
    raise RuntimeError(f"MODEL_NOT_FOUND: no Gemini model answered for this key ({str(missing)[:200]})")


# ------------------------------------------------------------------------------ panel
SUGGESTIONS = ["Which districts flood most often?", "What happened in Kuala Krai in December 2014?",
               "Why is the west coast harder to predict?"]


def error_message(err):
    if "API key not valid" in err or "API_KEY_INVALID" in err:
        return "The Gemini API key isn't valid. Check GEMINI_API_KEY in the app's secrets."
    if "PERMISSION_DENIED" in err or "403" in err:
        return ("Google refused this key. Make sure it was created for the Gemini API (aistudio.google.com) or for a "
                f"project with that API enabled. Details: {err[:320]}")
    if any(c in err for c in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")):
        return "The assistant is busy right now. Please try again in a minute."
    if "timed out" in err.lower() or "timeout" in err.lower() or "DEADLINE" in err:
        return "The assistant took too long to answer. Please try again."
    if "MODEL_NOT_FOUND" in err or "NOT_FOUND" in err or "404" in err:
        return f"No Gemini model was available for this key. Set GEMINI_MODEL in the app's secrets. Details: {err[:240]}"
    return f"Something went wrong: {err[:160]}"


def render(pred, t, cfg, live=None, labels=None, official_info=None, hist=None):
    if not api_key():
        st.markdown("The assistant isn't switched on yet. Add a `GEMINI_API_KEY` to the app's secrets to enable it.")
        return
    ss = st.session_state
    ss.setdefault("chat", [])
    ss.setdefault("chat_count", 0)

    box = st.container(height=420, border=False)
    with st.form("ask_form", clear_on_submit=True, border=False):
        c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
        q = c1.text_input("Question", placeholder="Ask about floods in the 17 districts…", label_visibility="collapsed")
        sent = c2.form_submit_button("Send", width="stretch")
    picked = None
    if not ss.chat:
        tips = st.empty()
        cols = tips.columns(len(SUGGESTIONS))
        for col, s in zip(cols, SUGGESTIONS):
            if col.button(s, width="stretch"):
                picked = s
    question = picked or (q.strip() if sent and q else None)
    if question and not ss.chat:
        tips.empty()

    with box:
        for m in ss.chat:
            with st.chat_message(m["role"], avatar=USER_AVATAR if m["role"] == "user" else BOT_AVATAR):
                st.markdown(m["text"])
        if question:
            with st.chat_message("user", avatar=USER_AVATAR):
                st.markdown(question)
            with st.chat_message("assistant", avatar=BOT_AVATAR):
                if ss.chat_count >= MAX_QUESTIONS:
                    answer = "You've reached the question limit for this visit. Please reload the page later."
                    st.markdown(answer)
                else:
                    try:
                        if "chat_context" not in ss:                # built once per visit
                            ss.chat_context = build_context(pred, t, cfg, live, labels, official_info)
                        stream = ask_stream(question, ss.chat, ss.chat_context, make_tools(pred if hist is None else hist, t["flood_events"],
                                                                                 t.get("recent_flood_reports")))
                        with st.spinner("Thinking…"):               # only until the first words arrive
                            first = next(stream, "")
                        if first:
                            answer = (st.write_stream(itertools.chain([first], stream)) or "").strip()
                        else:
                            answer = "Sorry, I couldn't produce an answer. Please rephrase the question."
                            st.markdown(answer)
                        ss.chat_count += 1
                    except Exception as e:
                        answer = error_message(str(e))
                        st.markdown(answer)
            ss.chat += [{"role": "user", "text": question}, {"role": "assistant", "text": answer}]
    st.caption("Answers use this project's data only. Questions are sent to Google Gemini, so don't include "
               "personal details. Not an official flood warning.")
