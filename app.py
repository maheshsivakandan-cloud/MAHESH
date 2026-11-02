"""
Flood Risk Outlook: Streamlit dashboard for "Predictive Flood Risk Analysis with Machine Learning in Malaysia".

    python -m streamlit run app.py

Reads app_data/ (written by train_models.py). The Live outlook page also calls the Open-Meteo APIs (live.py).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from live import build_outlook, risk_level

APP = Path(__file__).resolve().parent / "app_data"

# ------------------------------------------------------------------------------ look and feel
INK, MUTED, LINE, SOFT = "#1F2933", "#5F6B76", "#E3E7EA", "#F4F6F5"
ACCENT, ACCENT_2 = "#0F5E5A", "#B45309"
LEVELS = ["Normal", "Alert", "Warning", "Danger"]
LEVEL_COLOR = {"Normal": "#2E7D32", "Alert": "#E0A800", "Warning": "#E8710A", "Danger": "#C62828"}
LEVEL_NOTE = {"Normal": "Below half the alarm threshold", "Alert": "Approaching the alarm threshold",
              "Warning": "Above the alarm threshold", "Danger": "Well above the alarm threshold"}
MODEL_NAMES = {"xgboost": "XGBoost", "random_forest": "Random Forest",
               "rain_threshold": "Rainfall threshold", "climatology": "Climatology"}
MODEL_COLOR = {"XGBoost": ACCENT, "Random Forest": "#7C9A3D", "Rainfall threshold": "#9AA5AE",
               "Climatology": "#CDD3D8"}
FEATURE_LABEL = {
    "ne_monsoon": "Northeast monsoon season", "doy": "Day of year", "month": "Month", "is_east": "East coast",
    "rain_mm": "Rain today", "rain_lag1_mm": "Rain yesterday", "rain_3d_mm": "Rain, 3 days", "rain_7d_mm": "Rain, 7 days",
    "rain_14d_mm": "Rain, 14 days", "rain_30d_mm": "Rain, 30 days", "rain_max_7d_mm": "Wettest day, last 7 days",
    "api_k090": "Antecedent precipitation index", "rain_pct_rank": "Rain today vs climate",
    "rain_max_1h_mm": "Heaviest 1-hour rain", "rain_max_3h_mm": "Heaviest 3-hour rain",
    "rain_max_3h_7d_mm": "Heaviest 3-hour rain, last 7 days", "catch_rain_mm": "Catchment rain today",
    "catch_rain_lag1_mm": "Catchment rain yesterday", "catch_rain_3d_mm": "Catchment rain, 3 days",
    "catch_rain_7d_mm": "Catchment rain, 7 days", "catch_rain_14d_mm": "Catchment rain, 14 days",
    "catch_rain_30d_mm": "Catchment rain, 30 days", "catch_api_k090": "Catchment antecedent index",
    "discharge_m3s": "River discharge", "discharge_lag1_m3s": "River discharge yesterday",
    "discharge_change_1d": "Change in discharge", "discharge_max_3d_m3s": "Peak discharge, 3 days",
    "discharge_ratio_to_median": "Discharge vs normal", "temp_mean_c": "Temperature", "rh_mean_pct": "Humidity",
    "wind_max_kmh": "Maximum wind", "past_flood_days_365d": "Flood days, past year"}
REGION_NAMES = {"all": "All districts", "east_coast": "East coast", "west_coast": "West coast"}
REGION_COLOR = {"East coast": ACCENT, "West coast": ACCENT_2}
BACKTESTS = {"December 2014, Kelantan and Terengganu": ("backtest_2014_kelantan", "2014-12-01", "2015-01-15", "east_coast"),
             "December 2021, Klang Valley": ("backtest_2021_klang", "2021-12-05", "2022-01-10", "west_coast")}

tpl = go.layout.Template(pio.templates["simple_white"])
tpl.layout.update(font=dict(family="Source Sans Pro, Segoe UI, sans-serif", color=INK, size=13),
                  colorway=[ACCENT, ACCENT_2, "#7C9A3D", "#9AA5AE", "#6D4C7D", "#C2A14D"],
                  xaxis=dict(gridcolor="#EEF1F3", showgrid=False, linecolor="#C9D0D5"),
                  yaxis=dict(gridcolor="#EEF1F3", showgrid=True, linecolor="#C9D0D5"),
                  legend=dict(bgcolor="rgba(255,255,255,0)"), margin=dict(t=30, l=10, r=10, b=10))
pio.templates["portal"] = tpl
pio.templates.default = "portal"

st.set_page_config(page_title="Flood Risk Outlook", layout="wide")
st.markdown(f"""
<style>
  .block-container {{padding-top: 1.2rem; max-width: 1280px;}}
  .portal-head {{border-bottom: 3px solid {ACCENT}; padding: 0.2rem 0 0.8rem 0; margin-bottom: 1.2rem;}}
  .portal-kicker {{color: {ACCENT}; font-size: 0.78rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;}}
  .portal-title {{color: {INK}; font-size: 1.9rem; font-weight: 700; line-height: 1.2; margin: 0.15rem 0;}}
  .portal-sub {{color: {MUTED}; font-size: 0.95rem;}}
  .card {{border: 1px solid {LINE}; border-top: 4px solid {ACCENT}; border-radius: 6px; padding: 0.8rem 1rem;
          background: #fff; height: 100%;}}
  .card .label {{color: {MUTED}; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em;}}
  .card .value {{color: {INK}; font-size: 1.75rem; font-weight: 700; line-height: 1.25;}}
  .card .note {{color: {MUTED}; font-size: 0.82rem;}}
  .finding {{border-left: 4px solid {ACCENT}; background: {SOFT}; padding: 0.8rem 1rem; border-radius: 0 6px 6px 0;
             height: 100%;}}
  .finding h4 {{margin: 0 0 0.3rem 0; font-size: 1rem; color: {INK};}}
  .finding p {{margin: 0; color: {INK}; font-size: 0.92rem;}}
  .pill {{display: inline-block; padding: 0.1rem 0.6rem; border-radius: 999px; color: #fff; font-size: 0.8rem;
          font-weight: 600; margin-right: 0.3rem;}}
  .notice {{border: 1px solid #E8D9B5; background: #FFF8E6; color: #5B4A1A; padding: 0.6rem 0.9rem; border-radius: 6px;
            font-size: 0.88rem;}}
  .foot {{color: {MUTED}; font-size: 0.8rem; border-top: 1px solid {LINE}; margin-top: 2rem; padding-top: 0.6rem;}}
  h2, h3 {{color: {INK};}}
</style>""", unsafe_allow_html=True)


def header(title, sub):
    st.markdown(f'<div class="portal-head"><div class="portal-kicker">Flood Risk Outlook · Peninsular Malaysia</div>'
                f'<div class="portal-title">{title}</div><div class="portal-sub">{sub}</div></div>',
                unsafe_allow_html=True)


def cards(items):
    for col, (label, value, note, color) in zip(st.columns(len(items)), items):
        col.markdown(f'<div class="card" style="border-top-color:{color or ACCENT}"><div class="label">{label}</div>'
                     f'<div class="value">{value}</div><div class="note">{note}</div></div>', unsafe_allow_html=True)


def pill(level):
    return f'<span class="pill" style="background:{LEVEL_COLOR[level]}">{level}</span>'


def footer():
    st.markdown('<div class="foot">Research prototype for a final-year project (Faculty of Defence Science and '
                'Technology, UPNM). Not an official warning system. For official flood information refer to JPS Public '
                'Infobanjir, MetMalaysia and NADMA.</div>', unsafe_allow_html=True)


def level_table(df, cols, rename):
    show = df[cols].rename(columns=rename)
    return show.style.map(lambda v: f"background-color:{LEVEL_COLOR[v]};color:white;font-weight:600"
                          if v in LEVEL_COLOR else "", subset=["Level"])


def district_map(df, height=520, zoom=6.0, center=(4.4, 102.3)):
    df = df.assign(level=pd.Categorical(df.level, LEVELS))
    fig = px.choropleth_map(df, geojson=DISTRICTS, locations="unit_id", featureidkey="properties.unit_id",
                            color="level", color_discrete_map=LEVEL_COLOR, category_orders={"level": LEVELS},
                            hover_name="district", hover_data={"unit_id": False, "probability": ":.2f", "level": True},
                            map_style="carto-positron", zoom=zoom, center={"lat": center[0], "lon": center[1]},
                            opacity=0.75, height=height)
    fig.update_traces(marker_line_color="white", marker_line_width=1)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(title="", orientation="h", y=0.01, x=0.01,
                                                                   bgcolor="rgba(255,255,255,0.85)"))
    return fig


# ------------------------------------------------------------------------------ data
@st.cache_data
def load():
    pred = pd.read_csv(APP / "predictions.csv", parse_dates=["date"])
    t = {n: pd.read_csv(APP / f"{n}.csv") for n in
         ("cv_metrics", "backtest_metrics", "backtest_events", "generalisation_metrics", "feature_importance",
          "flood_events", "unit_static")}
    ab = APP / "ablation_metrics.csv"                         # written last by train_models.py
    t["ablation_metrics"] = pd.read_csv(ab) if ab.exists() else pd.DataFrame()
    cfg = json.loads((APP / "model_config.json").read_text())
    districts = json.loads((APP / "districts.geojson").read_text())
    catchments = json.loads((APP / "catchments_v2.geojson").read_text())
    thr = pred.region.map(cfg["thresholds"]["xgboost"])
    pred["probability"] = pred.p_xgboost
    pred["level"] = risk_level(pred.p_xgboost, thr)
    return pred, t, cfg, districts, catchments


@st.cache_data(ttl=1800, show_spinner="Fetching the latest weather and river forecasts")
def live_outlook():
    """Cached for 30 minutes, failures included, so an unavailable API does not slow every page load."""
    try:
        f = build_outlook()
        return f, f.attrs
    except Exception as e:                                   # network error or API overload
        return None, str(e)


PRED, T, CFG, DISTRICTS, CATCHMENTS = load()
CV = T["cv_metrics"][T["cv_metrics"].fold.astype(str) == "pooled"].set_index(["region", "model"])


def try_live():
    return live_outlook()


# ============================================================================== pages
def page_home():
    header("Next-day flood risk for 17 districts",
           "Kelantan, Terengganu, Klang and Langat river basins. Machine-learning outlook with backtests on the "
           "December 2014 and December 2021 floods.")
    cards([("Study period", "2010 to 2024", "5,479 days, daily", None),
           ("Districts", "17", "10 east coast, 7 west coast", None),
           ("Verified flood days", f"{int(PRED.flood.sum()):,}", "district-days with a cited report", None),
           ("Flood events", f"{T['flood_events'].event_id.nunique()}", "news and official sources", None)])
    st.write("")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Latest outlook")
        f, meta = try_live()
        if f is not None:
            tm = f[f.date == meta["today"]]
            counts = tm.level.value_counts().reindex(LEVELS, fill_value=0)
            st.markdown(" ".join(f"{pill(l)} {counts[l]}" for l in LEVELS) +
                        f'<span style="color:{MUTED};font-size:0.85rem;margin-left:0.6rem">risk for '
                        f'{(meta["today"] + pd.Timedelta(days=1)):%d %b %Y} · updated {meta["fetched"]}</span>',
                        unsafe_allow_html=True)
            st.plotly_chart(district_map(tm.assign(probability=tm.p), height=430), width="stretch")
        else:
            st.markdown(f'<div class="notice">The live forecast service is not available right now ({meta}). '
                        f'Showing the model on the last day of the historical record, 31 December 2024, instead.'
                        f'</div>', unsafe_allow_html=True)
            last = PRED[PRED.date == PRED.date.max()]
            st.plotly_chart(district_map(last, height=430), width="stretch")
    with right:
        st.subheader("What the study found")
        e, w = CV.loc[("east_coast", "xgboost")], CV.loc[("east_coast", "rain_threshold")]
        g = T["generalisation_metrics"].query("scheme == 'random_split' and model == 'xgboost' and region == 'all'")
        top = T["feature_importance"].iloc[0]
        b14 = T["backtest_events"].query("scheme == 'backtest_2014_kelantan' and model == 'xgboost' and region == 'east_coast'")
        for h, p in [
            ("Machine learning beats simple rules on the east coast",
             f"XGBoost reaches an F1 of {e.f1:.2f} for flood days, against {w.f1:.2f} for a rainfall threshold "
             f"and {CV.loc[('east_coast', 'climatology')].f1:.2f} for climatology."),
            ("West-coast flash floods remain hard",
             f"All methods score below {CV.xs('west_coast').f1.max():.2f} F1 on the west coast: short cloudbursts are "
             "smoothed out of daily reanalysis rain, and there are only 32 training flood days."),
            ("Backtesting tells a different story from a random split",
             f"A random split gives XGBoost an F1 of {g.f1.iloc[0]:.2f}; tested on unseen years it falls to "
             f"{CV.loc[('all', 'xgboost')].f1:.2f}. In December 2014 it flagged {int(b14.detected.sum())} of "
             f"{len(b14)} flooded districts."),
            ("Season, river flow and accumulated rain drive the predictions",
             f"The most important input is {top.feature.replace('_', ' ')} ({top.group.lower()}), followed by "
             "river discharge and multi-day rainfall."),
        ]:
            st.markdown(f'<div class="finding"><h4>{h}</h4><p>{p}</p></div>', unsafe_allow_html=True)
            st.write("")

    st.subheader("Study area")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        reg = pd.DataFrame([{"unit_id": f["properties"]["unit_id"], "district": f["properties"]["district"],
                             "region": REGION_NAMES[f["properties"]["region"]]} for f in DISTRICTS["features"]])
        fig = px.choropleth_map(reg, geojson=DISTRICTS, locations="unit_id", featureidkey="properties.unit_id",
                                color="region", color_discrete_map=REGION_COLOR, hover_name="district",
                                hover_data={"unit_id": False}, map_style="carto-positron", zoom=6.0,
                                center={"lat": 4.4, "lon": 102.3}, opacity=0.55, height=480)
        lon, lat = [], []
        for ft in CATCHMENTS["features"]:
            if ft["properties"]["unit_id"] in ("K01", "T01", "T03", "T04", "W01", "L03"):
                for poly in ft["geometry"]["coordinates"]:
                    ring = np.array(poly[0])
                    lon += ring[:, 0].tolist() + [None]
                    lat += ring[:, 1].tolist() + [None]
        fig.add_trace(go.Scattermap(lon=lon, lat=lat, mode="lines", hoverinfo="skip",
                                    line=dict(width=0.6, color="#7A8791"), showlegend=False))
        fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(title="", y=0.99, x=0.01))
        st.plotly_chart(fig, width="stretch")
        st.caption("Shaded: study districts. Grey outlines: river catchments that drain into them (HydroBASINS).")
    with c2:
        y = PRED.assign(year=PRED.date.dt.year).groupby(["year", "region"]).flood.sum().reset_index()
        y["region"] = y.region.map(REGION_NAMES)
        fig = px.bar(y, x="year", y="flood", color="region", color_discrete_map=REGION_COLOR, height=440,
                     labels={"flood": "Verified flood days", "year": "", "region": ""},
                     title="Verified flood days per year")
        fig.update_layout(legend=dict(orientation="h", y=-0.12))
        st.plotly_chart(fig, width="stretch")
        st.caption("Fewer labels before 2017 reflect less online reporting, not fewer floods.")
    footer()


def page_live():
    header("Live outlook", "Flood risk for the next two days, from today's weather and river forecasts.")
    f, meta = try_live()
    if f is None:
        st.markdown(f'<div class="notice">The forecast service (Open-Meteo) is not reachable or is overloaded right '
                    f'now: {meta}. Try again in a few minutes.</div>', unsafe_allow_html=True)
        if st.button("Retry now"):
            live_outlook.clear()
            st.rerun()
        footer()
        return
    today = meta["today"]
    day = st.segmented_control("Risk for", ["Tomorrow", "Day after tomorrow"], default="Tomorrow")
    base = today if day != "Day after tomorrow" else today + pd.Timedelta(days=1)
    cur = f[f.date == base].copy()
    cur["probability"] = cur.p
    counts = cur.level.value_counts().reindex(LEVELS, fill_value=0)
    cards([(l, counts[l], LEVEL_NOTE[l], LEVEL_COLOR[l]) for l in LEVELS])
    st.write("")
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.markdown(f"**Risk for {(base + pd.Timedelta(days=1)):%A, %d %B %Y}**")
        st.plotly_chart(district_map(cur, height=520), width="stretch")
    with c2:
        cur["Rain on day (mm)"] = cur.rain_mm.round(1)
        cur["Rain, 7 days (mm)"] = cur.rain_7d_mm.round(0)
        cur["River flow vs normal"] = cur.discharge_ratio_to_median.round(1)
        st.dataframe(level_table(cur.sort_values("p", ascending=False),
                                 ["district", "level", "p", "Rain on day (mm)", "Rain, 7 days (mm)", "River flow vs normal"],
                                 {"district": "District", "level": "Level", "p": "Probability"}),
                     hide_index=True, width="stretch", height=520,
                     column_config={"Probability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})

    st.subheader("Rainfall and river flow, last 30 days and forecast")
    dname = st.selectbox("District", sorted(f.district.unique()))
    s = f[(f.district == dname) & (f.date >= today - pd.Timedelta(days=30))]
    fig = go.Figure()
    fig.add_bar(x=s.date, y=s.rain_mm, name="Rain (mm/day)", marker_color=np.where(s.is_forecast, "#C9D0D5", "#7A8B99"))
    fig.add_scatter(x=s.date, y=s.discharge_m3s, name="River discharge (m³/s)", yaxis="y2", line=dict(color=ACCENT, width=2.5))
    fig.add_vline(x=today, line_dash="dot", line_color=MUTED)
    fig.update_layout(height=360, yaxis=dict(title="Rain (mm)"), legend=dict(orientation="h", y=1.12),
                      yaxis2=dict(title="Discharge (m³/s)", overlaying="y", side="right", showgrid=False))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Light bars are forecast days. Updated {meta['fetched']}. Weather: Open-Meteo forecast models; river "
               "flow: GloFAS via Open-Meteo.")
    st.markdown('<div class="notice">How to read this: the model was trained on reanalysis data (ERA5, GloFAS-ERA5) and '
                'is applied here to operational forecasts, which can differ in rainfall amounts. Recent flood history is '
                'not known live and is set to zero. Treat this page as a demonstration of the method.</div>',
                unsafe_allow_html=True)
    footer()


def page_history():
    header("Historical risk map", "Replay the model's next-day risk for any day from 2010 to 2024.")
    c1, c2 = st.columns([1, 3])
    day = c1.date_input("Date (risk is for the following day)", value=pd.Timestamp("2021-12-17"),
                        min_value=PRED.date.min(), max_value=PRED.date.max())
    cur = PRED[PRED.date == pd.Timestamp(day)].copy()
    src = cur.score_source.iloc[0]
    c2.markdown(f'<div class="notice" style="margin-top:1.7rem">'
                + ("Scores on this date come from a model that did not see this year (out-of-fold)."
                   if src == "out_of_fold" else "Scores on this date come from the final model, which never trained "
                                                 "on this window.") + '</div>', unsafe_allow_html=True)
    floods = cur[cur.flood_next_day == 1].district.tolist()
    counts = cur.level.value_counts().reindex(LEVELS, fill_value=0)
    cards([(l, counts[l], LEVEL_NOTE[l], LEVEL_COLOR[l]) for l in LEVELS] +
          [("Floods reported next day", len(floods), ", ".join(floods) or "none", INK)])
    st.write("")
    a, b = st.columns([1, 1], gap="large")
    a.plotly_chart(district_map(cur, height=520), width="stretch")
    cur["Flood reported next day"] = np.where(cur.flood_next_day == 1, "Yes", "")
    cur[["rain_mm", "rain_7d_mm", "discharge_ratio_to_median"]] = cur[["rain_mm", "rain_7d_mm",
                                                                       "discharge_ratio_to_median"]].round(1)
    b.dataframe(level_table(cur.sort_values("probability", ascending=False),
                            ["district", "level", "probability", "Flood reported next day", "rain_mm", "rain_7d_mm",
                             "discharge_ratio_to_median"],
                            {"district": "District", "level": "Level", "probability": "Probability",
                             "rain_mm": "Rain (mm)", "rain_7d_mm": "Rain, 7 days (mm)",
                             "discharge_ratio_to_median": "River flow vs normal"}),
                hide_index=True, width="stretch", height=520,
                column_config={"Probability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
    footer()


def page_backtest():
    header("Event backtests", "The two named disasters were held out of training. The final models are replayed "
                              "day by day over each event.")
    c1, c2 = st.columns([2, 1])
    ev = c1.radio("Event", list(BACKTESTS), horizontal=True)
    model = c2.selectbox("Model", list(MODEL_NAMES), format_func=MODEL_NAMES.get)
    split, a, z, focus = BACKTESTS[ev]
    win = PRED[(PRED.split == split) & PRED.date.between(a, z)].copy()
    win["probability"] = win[f"p_{model}"]
    win["level"] = risk_level(win.probability, win.region.map(CFG["thresholds"][model]))
    bm = T["backtest_metrics"].query("scheme == @split and model == @model").set_index("region")
    be = T["backtest_events"].query("scheme == @split and model == @model and region == @focus")
    cards([("Flooded districts", len(be), REGION_NAMES[focus], None),
           ("Detected", f"{int(be.detected.sum())} of {len(be)}", "alarm on at least one flood day", None),
           ("Recall", f"{bm.loc[focus, 'recall']:.2f}", "share of flood days flagged", None),
           ("Precision", f"{bm.loc[focus, 'precision']:.2f}", "share of alarms that were floods", None),
           ("False alarm days", int(bm.loc["all", "fp"]), "all 17 districts in the window", None)])
    st.write("")
    days = sorted(win.date.unique())
    day = st.select_slider("Day", options=days, value=days[len(days) // 3],
                           format_func=lambda x: pd.Timestamp(x).strftime("%d %b %Y"))
    l, r = st.columns([1, 1], gap="large")
    with l:
        st.plotly_chart(district_map(win[win.date == day], height=480), width="stretch")
    with r:
        districts = sorted(win[win.region == focus].district.unique())
        worst = ["Kuala Krai", "Kota Bharu", "Pasir Mas", "Gua Musang"] if focus == "east_coast" else \
            ["Petaling (Shah Alam)", "Hulu Langat (Kajang)", "Klang", "Kuala Lumpur"]
        sel = st.multiselect("Districts", districts, default=[x for x in worst if x in districts])
        w = win[win.district.isin(sel)]
        fig = px.line(w, x="date", y="probability", color="district", height=400,
                      labels={"probability": "Next-day flood probability", "date": "", "district": ""})
        fl = w[w.flood_next_day == 1]
        fig.add_scatter(x=fl.date, y=fl.probability, mode="markers", name="Flood reported next day",
                        marker=dict(symbol="x", size=8, color=INK))
        if model in ("xgboost", "random_forest"):
            thr = CFG["thresholds"][model][focus]
            fig.add_hline(y=thr, line_dash="dash", line_color=LEVEL_COLOR["Warning"],
                          annotation_text=f"alarm threshold {thr:.2f}", annotation_font_color=MUTED)
        fig.add_vline(x=pd.Timestamp(day), line_color="#C9D0D5")
        fig.update_layout(legend=dict(orientation="h", y=-0.15), yaxis_range=[0, 1.02])
        st.plotly_chart(fig, width="stretch")

    st.subheader("District by district")
    st.dataframe(be[["district", "flood_days", "detected", "onset_alarm", "days_alarmed", "max_prob"]]
                 .rename(columns={"district": "District", "flood_days": "Flood days", "detected": "Detected",
                                  "onset_alarm": "Alarm before first flood day", "days_alarmed": "Days alarmed",
                                  "max_prob": "Highest probability"}).round(2), hide_index=True, width="stretch")
    st.subheader("All models on this event")
    allm = T["backtest_metrics"].query("scheme == @split and region == @focus").copy()
    evs = T["backtest_events"].query("scheme == @split and region == @focus").groupby("model").detected.agg(["sum", "count"])
    allm["Districts detected"] = allm.model.map(lambda m: f"{evs.loc[m, 'sum']} of {evs.loc[m, 'count']}")
    allm["Model"] = allm.model.map(MODEL_NAMES)
    st.dataframe(allm[["Model", "precision", "recall", "f1", "Districts detected", "fp"]]
                 .rename(columns={"precision": "Precision", "recall": "Recall", "f1": "F1", "fp": "False alarm days"})
                 .round(2), hide_index=True, width="stretch")
    footer()


def page_evaluation():
    header("Model evaluation", "Precision, recall and F1 for the flood class, with simple baselines for comparison "
                               "(research questions 2 and 3).")
    tabs = st.tabs(["Models vs baselines", "Evaluation schemes", "Cross-coast transfer", "By year block",
                    "Confusion matrices"])
    pooled = T["cv_metrics"][T["cv_metrics"].fold.astype(str) == "pooled"].copy()
    pooled["Model"], pooled["Region"] = pooled.model.map(MODEL_NAMES), pooled.region.map(REGION_NAMES)
    order = {"Model": [MODEL_NAMES[m] for m in ("xgboost", "random_forest", "rain_threshold", "climatology")]}
    with tabs[0]:
        st.markdown("Each block of years (2010–17, 2018–21, 2022, 2023, 2024) is predicted by models trained on the "
                    "other years. Settings and alarm thresholds are chosen using the training years only.")
        metric = st.segmented_control("Metric", ["F1", "Recall", "Precision", "PR-AUC", "ROC-AUC", "Event recall"],
                                      default="F1", key="m_rq2")
        col = {"F1": "f1", "Recall": "recall", "Precision": "precision", "PR-AUC": "pr_auc", "ROC-AUC": "roc_auc",
               "Event recall": "event_recall"}[metric or "F1"]
        fig = px.bar(pooled, x="Region", y=col, color="Model", barmode="group", text_auto=".2f", height=420,
                     color_discrete_map=MODEL_COLOR, category_orders=order, labels={col: metric, "Region": ""})
        fig.update_layout(yaxis_range=[0, 1.05], legend=dict(orientation="h", y=1.1, title=""))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(pooled[["Model", "Region", "precision", "recall", "f1", "pr_auc", "roc_auc", "events_detected",
                             "events", "tp", "fp", "fn"]]
                     .rename(columns={"precision": "Precision", "recall": "Recall", "f1": "F1", "pr_auc": "PR-AUC",
                                      "roc_auc": "ROC-AUC", "events_detected": "Events detected", "events": "Events",
                                      "tp": "True alarms", "fp": "False alarms", "fn": "Missed flood days"}).round(3),
                     hide_index=True, width="stretch")
    with tabs[1]:
        gm, bt = T["generalisation_metrics"], T["backtest_metrics"]
        rows = []
        for m in ("xgboost", "random_forest", "rain_threshold"):
            for scheme, df, reg in [("Random 80/20 split", gm.query("scheme == 'random_split'"), "all"),
                                    ("Year-block CV", pooled, "all"),
                                    ("Backtest Dec 2014 (east)", bt.query("scheme == 'backtest_2014_kelantan'"), "east_coast"),
                                    ("Backtest Dec 2021 (west)", bt.query("scheme == 'backtest_2021_klang'"), "west_coast")]:
                r = df[(df.model == m) & (df.region == reg)]
                rows.append(dict(Model=MODEL_NAMES[m], Evaluation=scheme, F1=r.f1.iloc[0], Recall=r.recall.iloc[0],
                                 Precision=r.precision.iloc[0]))
        comp = pd.DataFrame(rows)
        metric = st.segmented_control("Metric", ["F1", "Recall", "Precision"], default="F1", key="m_rq3") or "F1"
        fig = px.bar(comp, x="Evaluation", y=metric, color="Model", barmode="group", text_auto=".2f", height=420,
                     color_discrete_map=MODEL_COLOR, labels={"Evaluation": ""})
        fig.update_layout(yaxis_range=[0, 1.05], legend=dict(orientation="h", y=1.1, title=""))
        st.plotly_chart(fig, width="stretch")
        st.markdown("A random split puts days from the same flood in both the training and the test set, so it "
                    "overstates skill. Year blocks and the two backtests test on periods the model has never seen.")
    with tabs[2]:
        cc = T["generalisation_metrics"][T["generalisation_metrics"].scheme.str.startswith("train_")].copy()
        cc["Experiment"] = cc.scheme.map({"train_east_coast_test_west_coast": "Train on east coast, test on west coast",
                                          "train_west_coast_test_east_coast": "Train on west coast, test on east coast"})
        st.dataframe(cc[["Experiment", "positives", "precision", "recall", "f1", "pr_auc", "event_recall"]]
                     .rename(columns={"positives": "Flood days tested", "precision": "Precision", "recall": "Recall",
                                      "f1": "F1", "pr_auc": "PR-AUC", "event_recall": "Event recall"}).round(3),
                     hide_index=True, width="stretch")
        st.markdown("A model trained on one coast does not carry over to the other. Monsoon floods on the east coast "
                    "follow days of accumulated rain and high river flow; west-coast flash floods follow short, "
                    "intense bursts.")
    with tabs[3]:
        pf = T["cv_metrics"][(T["cv_metrics"].fold.astype(str) != "pooled") & (T["cv_metrics"].region == "east_coast")].copy()
        pf["Model"] = pf.model.map(MODEL_NAMES)
        pf["Years"] = pf.fold.astype(str).map({"1": "2010–17", "2": "2018–21", "3": "2022", "4": "2023", "5": "2024"})
        fig = px.line(pf, x="Years", y="f1", color="Model", markers=True, height=380, color_discrete_map=MODEL_COLOR,
                      labels={"f1": "F1, east coast", "Years": ""})
        fig.update_layout(yaxis_range=[0, 1], legend=dict(orientation="h", y=1.12, title=""))
        st.plotly_chart(fig, width="stretch")
    with tabs[4]:
        reg = st.segmented_control("Region", list(REGION_NAMES), default="east_coast", format_func=REGION_NAMES.get) \
            or "east_coast"
        for col, m in zip(st.columns(4), MODEL_NAMES):
            r = pooled[(pooled.model == m) & (pooled.region == reg)].iloc[0]
            f = px.imshow([[r.tn, r.fp], [r.fn, r.tp]], text_auto=True, x=["Predicted: no flood", "Predicted: flood"],
                          y=["Actual: no flood", "Actual: flood"], color_continuous_scale=["#FFFFFF", ACCENT], height=280)
            f.update_layout(title=MODEL_NAMES[m], coloraxis_showscale=False, margin=dict(t=40, b=0, l=0, r=0))
            col.plotly_chart(f, width="stretch")
    footer()


def page_drivers():
    header("Flood drivers", "Which rainfall, river and terrain features matter most (research question 1).")
    imp = T["feature_importance"].copy()
    imp["feature"] = imp.feature.map(lambda f: FEATURE_LABEL.get(f, f.replace("_", " ")))
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        top = imp.sort_values("permutation_pr_auc_drop", ascending=False).head(15)
        fig = px.bar(top[::-1], x="permutation_pr_auc_drop", y="feature", color="group", orientation="h", height=520,
                     labels={"permutation_pr_auc_drop": "Drop in PR-AUC when the feature is shuffled", "feature": "",
                             "group": ""}, title="Permutation importance on unseen years (XGBoost)")
        fig.update_layout(legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch")
    with c2:
        g = imp.groupby("group")[["permutation_pr_auc_drop", "xgb_gain"]].sum().reset_index()
        fig = px.bar(g.sort_values("permutation_pr_auc_drop"), x="permutation_pr_auc_drop", y="group", orientation="h",
                     height=520, color_discrete_sequence=[ACCENT], title="Importance by feature group",
                     labels={"permutation_pr_auc_drop": "Summed PR-AUC drop", "group": ""})
        st.plotly_chart(fig, width="stretch")
    ab = T["ablation_metrics"].copy()
    if ab.empty:
        st.info("Feature ablation results are not available yet. Run train_models.py to create them.")
        page_drivers_rainfall()
        return
    st.subheader("What happens when a feature group is removed or added")
    base = ab[ab.variant == "All model features"].set_index("region").pr_auc
    ab["Change in PR-AUC"] = ab.pr_auc - ab.region.map(base)
    ab["Region"] = ab.region.map(REGION_NAMES)
    ab = ab[ab.variant != "All model features"]
    reg = st.segmented_control("Region", ["East coast", "West coast"], default="East coast", key="abl") or "East coast"
    s = ab[ab.Region == reg].sort_values("Change in PR-AUC")
    fig = px.bar(s, x="Change in PR-AUC", y="variant", orientation="h", height=420, text_auto=".3f",
                 color=np.where(s["Change in PR-AUC"] < 0, "Model gets worse", "Model gets better or no change"),
                 color_discrete_map={"Model gets worse": LEVEL_COLOR["Danger"], "Model gets better or no change": "#9AA5AE"},
                 labels={"variant": "", "color": ""})
    fig.update_layout(legend=dict(orientation="h", y=1.1, title=""))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Year-block cross-validation, XGBoost. Baseline PR-AUC with all model features: east "
               f"{base['east_coast']:.2f}, west {base['west_coast']:.3f}. Population density, district area and "
               "distance to river (proposal variables) are tested here; they did not improve the model, so the "
               "final model leaves them out.")
    page_drivers_rainfall()


def page_drivers_rainfall():
    st.subheader("How flood frequency rises with rainfall")
    t = PRED[PRED.split == "train_pool"].copy()
    t["7-day rain"] = pd.cut(t.rain_7d_mm, [0, 25, 50, 100, 150, 200, 300, 2000],
                             labels=["<25", "25–50", "50–100", "100–150", "150–200", "200–300", ">300"], include_lowest=True)
    r = t.groupby(["7-day rain", "region"], observed=True).flood_next_day.mean().mul(100).reset_index()
    r["region"] = r.region.map(REGION_NAMES)
    fig = px.bar(r, x="7-day rain", y="flood_next_day", color="region", barmode="group", height=360,
                 color_discrete_map=REGION_COLOR, labels={"flood_next_day": "Flood next day (% of days)",
                                                          "7-day rain": "Rain over the last 7 days (mm)", "region": ""})
    st.plotly_chart(fig, width="stretch")
    st.caption("East-coast flood frequency climbs steadily with accumulated rain. On the west coast the link is weak, "
               "because flash floods depend on hourly bursts that daily data misses.")
    footer()


def page_data():
    header("Data and exploratory analysis", "The 2010–2024 district-day dataset behind the models.")
    tabs = st.tabs(["Seasonality", "Flood vs no-flood days", "Correlations", "District profiles", "Time series"])
    d = PRED.copy()
    d["Region"] = d.region.map(REGION_NAMES)
    with tabs[0]:
        m = d.assign(month=d.date.dt.month).groupby(["month", "Region"]).agg(rain=("rain_mm", "mean"),
                                                                          floods=("flood", "sum")).reset_index()
        m["rain"] *= 30.4
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.line(m, x="month", y="rain", color="Region", markers=True, height=360,
                                color_discrete_map=REGION_COLOR, title="Average monthly rainfall (mm)",
                                labels={"rain": "mm", "month": "Month", "Region": ""}), width="stretch")
        c2.plotly_chart(px.bar(m, x="month", y="floods", color="Region", barmode="group", height=360,
                               color_discrete_map=REGION_COLOR, title="Verified flood days by month",
                               labels={"floods": "District flood days", "month": "Month", "Region": ""}), width="stretch")
        st.caption("East-coast floods cluster in the northeast monsoon (November to January). West-coast rain peaks in "
                   "the inter-monsoon months (April and November).")
    with tabs[1]:
        var = st.selectbox("Variable", ["rain_7d_mm", "api_k090", "discharge_ratio_to_median", "rain_max_3h_mm", "rh_mean_pct"],
                           format_func={"rain_7d_mm": "Rain over 7 days (mm)", "api_k090": "Antecedent precipitation index",
                                        "discharge_ratio_to_median": "River flow vs normal",
                                        "rain_max_3h_mm": "Heaviest 3-hour rain (mm)", "rh_mean_pct": "Humidity (%)"}.get)
        s = d[d.split == "train_pool"].assign(Outcome=lambda x: np.where(x.flood_next_day == 1, "Flood next day", "No flood"))
        fig = px.box(s, x="Region", y=var, color="Outcome", points=False, height=420,
                     color_discrete_map={"Flood next day": LEVEL_COLOR["Danger"], "No flood": "#9AA5AE"},
                     labels={"Region": ""})
        fig.update_layout(legend=dict(orientation="h", y=1.1, title=""))
        st.plotly_chart(fig, width="stretch")
    with tabs[2]:
        cols = ["rain_mm", "rain_7d_mm", "catch_rain_7d_mm", "api_k090", "rain_max_3h_mm", "discharge_ratio_to_median",
                "rh_mean_pct", "temp_mean_c", "flood_next_day"]
        reg = st.segmented_control("Region", ["east_coast", "west_coast"], default="east_coast",
                                   format_func=REGION_NAMES.get, key="corr") or "east_coast"
        c = d[d.region == reg][cols].corr(method="spearman").round(2)
        fig = px.imshow(c, text_auto=True, color_continuous_scale=[ACCENT_2, "#FFFFFF", ACCENT], zmin=-1, zmax=1, height=560)
        st.plotly_chart(fig, width="stretch")
        st.caption("Spearman rank correlation, all district-days 2010–2024.")
    with tabs[3]:
        us = T["unit_static"].copy()
        fl = d.groupby("unit_id").agg(flood_days=("flood", "sum"), rain=("rain_mm", "mean"))
        us = us.join(fl, on="unit_id")
        us["Region"] = us.region.map(REGION_NAMES)
        st.dataframe(us[["district", "Region", "flood_days", "pop_density_km2", "district_area_km2", "catchment_area_km2",
                         "catchment_mean_elev_m", "catchment_mean_slope_deg", "local_pct_flat", "dist_to_river_km"]]
                     .assign(rain=(us.rain * 365).round(0))
                     .rename(columns={"district": "District", "flood_days": "Flood days", "pop_density_km2": "People per km²",
                                      "district_area_km2": "District area (km²)", "catchment_area_km2": "Catchment (km²)",
                                      "catchment_mean_elev_m": "Catchment elevation (m)",
                                      "catchment_mean_slope_deg": "Catchment slope (°)", "local_pct_flat": "Flat floodplain (%)",
                                      "dist_to_river_km": "Centre to river (km)", "rain": "Annual rain (mm)"}).round(1),
                     hide_index=True, width="stretch")
    with tabs[4]:
        c1, c2 = st.columns([1, 2])
        names = sorted(d.district.unique())
        dn = c1.selectbox("District", names, index=names.index("Kuala Krai"))
        rng = c2.slider("Period", min_value=d.date.min().to_pydatetime(), max_value=d.date.max().to_pydatetime(),
                        value=(pd.Timestamp("2014-10-01").to_pydatetime(), pd.Timestamp("2015-02-28").to_pydatetime()),
                        format="MMM YYYY")
        s = d[(d.district == dn) & d.date.between(*rng)]
        fig = go.Figure()
        fig.add_bar(x=s.date, y=s.rain_mm, name="Rain (mm/day)", marker_color="#7A8B99")
        fig.add_scatter(x=s.date, y=s.discharge_m3s, name="River discharge (m³/s)", yaxis="y2", line=dict(color=ACCENT, width=2))
        for dt in s.date[s.flood == 1]:
            fig.add_vrect(x0=dt - pd.Timedelta(hours=12), x1=dt + pd.Timedelta(hours=12), fillcolor=LEVEL_COLOR["Danger"],
                          opacity=0.15, line_width=0)
        fig.update_layout(height=380, yaxis=dict(title="Rain (mm)"), legend=dict(orientation="h", y=1.12),
                          yaxis2=dict(title="Discharge (m³/s)", overlaying="y", side="right", showgrid=False))
        st.plotly_chart(fig, width="stretch")
        f2 = px.area(s, x="date", y="probability", height=220, labels={"probability": "Flood probability", "date": ""},
                     color_discrete_sequence=[ACCENT])
        f2.update_layout(yaxis_range=[0, 1])
        st.plotly_chart(f2, width="stretch")
        st.caption("Red bands: verified flood days. Lower panel: XGBoost next-day flood probability.")
        st.download_button("Download this selection (CSV)", s.drop(columns=["Region"]).to_csv(index=False),
                           file_name=f"{dn}_flood_data.csv")
    footer()


def page_method():
    header("Methodology", "How each step of the proposal was carried out, the data sources, and the limits of the results.")
    st.subheader("From proposal to delivery")
    plan = pd.DataFrame([
        ("Objective 1", "Compile a historical flood dataset (rainfall, hydrology, elevation, land use, administrative)",
         "93,143 district-days, 2010–2024: rainfall, river flow, weather, terrain, catchments, population density, "
         "JPS thresholds and 731 verified flood days", "Done"),
        ("Objective 2", "Train tree-based models to predict district flood risk", "Random Forest and XGBoost, class-"
         "weighted, predicting a flood the next day", "Done"),
        ("Objective 3", "Compare with a threshold and climatology baseline using precision, recall and F1",
         "Both baselines, scored on the same folds; F1, precision, recall, PR-AUC, ROC-AUC, confusion matrices", "Done"),
        ("Step 3", "Exploratory data analysis", "Data and EDA page: seasonality, distributions, correlations", "Done"),
        ("Step 4", "Feature engineering: rain accumulation, slope, distance to river, urbanisation, history",
         "3/7/14/30-day rain, antecedent index, catchment rain, rain intensity, slope, flood history. Distance to river "
         "and population density were built and tested (Flood drivers page) but left out of the final model",
         "Done"),
        ("Step 6", "Evaluate per region", "East and west coast reported separately", "Done"),
        ("Step 7", "Backtest Dec 2014 and Dec 2021", "Both windows held out of training and replayed", "Done"),
        ("Section 3.12", "Train on one coast, test on the other", "Cross-coast transfer tab", "Done"),
        ("Step 8", "Live-demo dashboard in Streamlit", "This dashboard, including a live outlook", "Done"),
    ], columns=["Proposal item", "What was planned", "What was delivered", "Status"])
    st.dataframe(plan, hide_index=True, width="stretch")
    st.markdown("**Changes from the proposal.** Stratified k-fold was replaced by year-block cross-validation, "
                "because random folds leak days of the same flood into training and testing. JPS station rainfall and "
                "water level are not publicly downloadable for 2010–2024, so ERA5 reanalysis rainfall and GloFAS river "
                "discharge are used instead; the official JPS alert, warning and danger levels are kept as reference.")

    st.subheader("Data sources")
    st.dataframe(pd.DataFrame([
        ("Rainfall, wind", "ERA5 reanalysis (ECMWF), 0.25°, daily and hourly", "Hersbach et al. (2020)"),
        ("Temperature, humidity", "ERA5-Land reanalysis, 0.1°", "Muñoz-Sabater et al. (2021)"),
        ("River discharge", "GloFAS-ERA5 river discharge reanalysis", "Harrigan et al. (2020)"),
        ("Terrain", "Copernicus DEM GLO-90", "European Space Agency (2024)"),
        ("Catchments", "HydroBASINS level 12", "Lehner and Grill (2013)"),
        ("District boundaries", "geoBoundaries Malaysia ADM2 (2020)", "Runfola et al. (2020)"),
        ("Population", "DOSM district population estimates (OpenDOSM)", "Department of Statistics Malaysia"),
        ("Flood thresholds", "JPS Public Infobanjir alert, warning and danger levels", "Jabatan Pengairan dan Saliran"),
        ("Flood labels", "News and official reports (Bernama, The Star, Malay Mail, Sinar Harian, NADMA/JPS statements)",
         "One cited source per label"),
        ("Live outlook", "Open-Meteo weather forecast and GloFAS flood forecast APIs", "Zippenfenig (2023)"),
    ], columns=["Variable", "Source", "Reference"]), hide_index=True, width="stretch")

    st.subheader("Validation design")
    st.markdown("""
- **Target:** a verified flood report in the district on the next day, predicted only from data available today.
- **Cross-validation:** leave-one-year-block-out (2010–17, 2018–21, 2022, 2023, 2024). Hyperparameters (by PR-AUC) and
  one alarm threshold per coast (by F1) are chosen by an inner cross-validation inside the training years.
- **Backtests:** December 2014 and December 2021 are never used for training.
- **Class imbalance (0.6% flood days):** class weights and label-confidence weights; no oversampling.
- **Risk levels:** Normal below half the alarm threshold, Alert up to the threshold, Warning above it, Danger well above
  it. These mirror the JPS level names but are model levels, not river levels.
""")
    st.subheader("Limitations")
    st.markdown("""
- Reanalysis rainfall captures 10–30% of the extreme totals measured by gauges in December 2014 and December 2021.
- River discharge is modelled flow, not observed JPS water level.
- Flood labels come from news coverage, which is sparse before 2017 and favours populated districts.
- The west coast has only 32 training flood days, so its results are uncertain.
- Distance to river is measured from the district centre to its main river point, a coarse proxy.
""")
    footer()


nav = st.navigation([st.Page(page_home, title="Overview", default=True, url_path="overview"),
                     st.Page(page_live, title="Live outlook", url_path="live"),
                     st.Page(page_history, title="Historical map", url_path="history"),
                     st.Page(page_backtest, title="Event backtests", url_path="backtests"),
                     st.Page(page_evaluation, title="Model evaluation", url_path="evaluation"),
                     st.Page(page_drivers, title="Flood drivers", url_path="drivers"),
                     st.Page(page_data, title="Data and EDA", url_path="data"),
                     st.Page(page_method, title="Methodology", url_path="methodology")],
                    position="top")
nav.run()
