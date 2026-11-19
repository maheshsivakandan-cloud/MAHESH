"""
Flood Risk Outlook: Streamlit dashboard for "Predictive Flood Risk Analysis with Machine Learning in Malaysia".

    python -m streamlit run app.py

Reads app_data/ (written by train_models.py). The dashboard's live view calls Open-Meteo through live.py.
"""
import json
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

import chat
import news
import official
from live import build_outlook, risk_index, risk_level

APP = Path(__file__).resolve().parent / "app_data"

# ------------------------------------------------------------------------------ design
INK, MUTED, FAINT, LINE = "#101828", "#667085", "#98A2B3", "#EAECF0"
ACCENT, ACCENT_2 = "#0F766E", "#C2410C"
LEVELS = ["Normal", "Alert", "Warning", "Danger"]
LEVEL_COLOR = {"Normal": "#12B76A", "Alert": "#F5B700", "Warning": "#F97316", "Danger": "#E5484D"}
LEVEL_SCALE = [[0, LEVEL_COLOR["Normal"]], [0.25, LEVEL_COLOR["Normal"]], [0.25, LEVEL_COLOR["Alert"]],
               [0.5, LEVEL_COLOR["Alert"]], [0.5, LEVEL_COLOR["Warning"]], [0.75, LEVEL_COLOR["Warning"]],
               [0.75, LEVEL_COLOR["Danger"]], [1, LEVEL_COLOR["Danger"]]]
LEVEL_TINT = {"Normal": "#ECFDF3", "Alert": "#FFF8DB", "Warning": "#FFF1E6", "Danger": "#FEECEC"}
MODEL_NAMES = {"xgboost": "XGBoost", "random_forest": "Random Forest",
               "rain_threshold": "Rainfall rule", "climatology": "Seasonal average"}
REGION_NAMES = {"all": "All districts", "east_coast": "East coast", "west_coast": "West coast"}
REGION_COLOR = {"East coast": ACCENT, "West coast": ACCENT_2}
EVENTS = {"Dec 2014 · Kelantan": ("backtest_2014_kelantan", "2014-12-10", "2015-01-10", "east_coast"),
          "Dec 2021 · Klang Valley": ("backtest_2021_klang", "2021-12-08", "2022-01-05", "west_coast")}
FEATURE_LABEL = {
    "ne_monsoon": "Monsoon season", "doy": "Time of year", "month": "Month", "is_east": "East coast",
    "rain_mm": "Rain today", "rain_lag1_mm": "Rain yesterday", "rain_3d_mm": "3-day rain", "rain_7d_mm": "7-day rain",
    "rain_14d_mm": "14-day rain", "rain_30d_mm": "30-day rain", "rain_max_7d_mm": "Wettest day this week",
    "api_k090": "Soil wetness (rain index)", "rain_pct_rank": "Rain vs normal",
    "rain_max_1h_mm": "Heaviest hour", "rain_max_3h_mm": "Heaviest 3 hours",
    "rain_max_3h_7d_mm": "Heaviest 3 hours this week", "catch_rain_mm": "Upstream rain today",
    "catch_rain_lag1_mm": "Upstream rain yesterday", "catch_rain_3d_mm": "Upstream 3-day rain",
    "catch_rain_7d_mm": "Upstream 7-day rain", "catch_rain_14d_mm": "Upstream 14-day rain",
    "catch_rain_30d_mm": "Upstream 30-day rain", "catch_api_k090": "Upstream wetness",
    "discharge_m3s": "River flow", "discharge_lag1_m3s": "River flow yesterday",
    "discharge_change_1d": "River flow change", "discharge_max_3d_m3s": "Peak river flow (3 days)",
    "discharge_ratio_to_median": "River flow vs normal", "temp_mean_c": "Temperature", "rh_mean_pct": "Humidity",
    "wind_max_kmh": "Wind", "past_flood_days_365d": "Floods in past year",
    "rain_imerg_mm": "Satellite rain (IMERG)", "imerg_3d_mm": "Satellite 3-day rain", "imerg_7d_mm": "Satellite 7-day rain",
    "imerg_max_7d_mm": "Satellite wettest day this week", "imerg_api_k090": "Satellite soil wetness",
    "rain_chirps_mm": "Satellite rain (CHIRPS)", "elev_centroid_m": "Town elevation",
    "elev_mean_m": "Area elevation", "relief_m": "Relief", "slope_centroid_deg": "Local slope",
    "catchment_area_km2": "Catchment size", "catchment_mean_elev_m": "Catchment elevation",
    "catchment_mean_slope_deg": "Catchment slope", "catchment_pct_steep": "Steep catchment share",
    "local_mean_elev_m": "Floodplain elevation", "local_mean_slope_deg": "Floodplain slope",
    "local_pct_flat": "Flat floodplain share"}
GROUP_LABEL = {"Satellite rainfall": "Satellite rain", "District rainfall": "Local rain", "Rain intensity": "Rain bursts", "Catchment rainfall": "Upstream rain",
               "River discharge": "River flow", "Weather": "Weather", "Terrain": "Terrain",
               "Season & region": "Season", "Flood history": "Flood history"}
GROUP_COLOR = {"Satellite rain": "#6D4C7D", "Local rain": "#0F766E", "Upstream rain": "#14B8A6", "Rain bursts": "#99F6E4", "River flow": "#C2410C",
               "Season": "#F5B700", "Weather": "#98A2B3", "Terrain": "#7C6F64", "Flood history": "#E5484D"}
PC = {"displayModeBar": False}

tpl = go.layout.Template(pio.templates["simple_white"])
tpl.layout.update(font=dict(family="Inter, Segoe UI, sans-serif", color=INK, size=13),
                  paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                  colorway=[ACCENT, ACCENT_2, "#14B8A6", "#98A2B3", "#F5B700"],
                  xaxis=dict(showgrid=False, linecolor=LINE, tickcolor=LINE, title_font_color=MUTED),
                  yaxis=dict(showgrid=True, gridcolor="#F2F4F7", linecolor="rgba(0,0,0,0)", ticks="",
                             title_font_color=MUTED),
                  title=dict(font=dict(size=15, color=INK), x=0, xanchor="left"),
                  legend=dict(bgcolor="rgba(0,0,0,0)", title_text=""),
                  hoverlabel=dict(bgcolor="white", bordercolor=LINE, font_color=INK),
                  margin=dict(t=40, l=8, r=8, b=8))
pio.templates["portal"] = tpl
pio.templates.default = "portal"

ASSETS = Path(__file__).resolve().parent / "assets"
BAND = 300                                                    # px of the teal header band (navigation included)


def contour_tile(w=640, h=BAND, stroke="white", opacity=0.09):
    """Faint topographic contour lines, seamless left to right (each wave's period divides the tile width)."""
    paths = []
    for i, y0 in enumerate(range(18, h, 22)):
        amp, per, ph = 6 + (i * 7) % 11, (w / 2, w, w / 4)[i % 3], i * 0.9
        pts = [(x, y0 + amp * np.sin(2 * np.pi * x / per + ph) + 3 * np.sin(2 * np.pi * x / (w / 4) + 2 * ph))
               for x in range(0, w + 1, 16)]
        paths.append("M" + " L".join(f"{x:.0f} {y:.1f}" for x, y in pts))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"><g fill="none" stroke="{stroke}" '
           f'stroke-opacity="{opacity}" stroke-width="1.2">' + "".join(f'<path d="{p}"/>' for p in paths) + "</g></svg>")
    return "data:image/svg+xml," + quote(svg)


st.set_page_config(page_title="Flood Risk Outlook", page_icon=str(ASSETS / "icon.png"), layout="wide")
st.logo(str(ASSETS / "logo.svg"), size="large")
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="st-"], .stMarkdown, button, input, textarea, select {{font-family: 'Inter', sans-serif !important;}}
.stApp {{background:
    url("{contour_tile()}") repeat-x top left / 640px {BAND}px,
    radial-gradient(1200px 300px at 85% 0%, rgba(126,240,221,.22), rgba(0,0,0,0) 60%) no-repeat top left / 100% {BAND}px,
    linear-gradient(120deg, #0B3B4A 0%, #0F5E5A 55%, #12796F 100%) no-repeat top left / 100% {BAND}px,
    url("{contour_tile(stroke='#0F5E5A', opacity=0.05)}") repeat 0 {BAND}px / 640px {BAND}px,
    linear-gradient(180deg, #EEF5F4 0px, #F4F7F7 {BAND + 400}px) no-repeat 0 {BAND}px / 100% 100%,
    #F4F7F7;}}
.kpi-grid {{display: grid; grid-template-columns: repeat(var(--n), minmax(0, 1fr)); gap: 14px;}}
@media (max-width: 760px) {{
  .kpi-grid {{grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px;}}
  .kpi {{padding: 10px 12px;}} .kpi-value {{font-size: 1.3rem;}}
  .title {{font-size: 1.55rem;}} .subtitle {{font-size: 0.88rem;}}
  [class*="st-key-card"] {{padding: 14px 12px 10px;}}
  .dlist td {{font-size: 0.82rem; padding: 6px 2px;}}
  .fc-grid {{grid-template-columns: repeat(4, minmax(0, 1fr));}}
}}
.alert {{background: #fff; border: 1px solid #FEDF89; border-left: 4px solid {"#E8A100"}; border-radius: 12px;
          padding: 10px 14px; margin-bottom: 8px;}}
.alert b {{color: {INK};}} .alert .meta {{color: {MUTED}; font-size: 0.8rem;}}
.fc-grid {{display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 8px; margin: 4px 0 10px;}}
.fc {{background: #F7FAFA; border: 1px solid {LINE}; border-radius: 10px; padding: 8px; text-align: center;}}
.fc .d {{font-size: 0.75rem; color: {MUTED}; font-weight: 600;}} .fc .s {{font-size: 0.74rem; color: {INK};
         min-height: 2.4em; margin: 4px 0;}} .fc .t {{font-size: 0.75rem; color: {MUTED};}}
@media (max-width: 760px) {{ .fc-grid {{grid-template-columns: repeat(4, minmax(0, 1fr));}} }}
[data-testid="stHeader"] {{background: transparent;}}
[data-testid="stTopNavLink"] p, [data-testid="stTopNavLink"] span {{color: rgba(255,255,255,.82) !important;
                                                                   font-weight: 500;}}
[data-testid="stTopNavLink"]:hover {{background: rgba(255,255,255,.10) !important;}}
[data-testid="stTopNavLink"][aria-current="page"], [data-testid="stTopNavLink"].active {{background: rgba(255,255,255,.16) !important;}}
[data-testid="stTopNavLink"][aria-current="page"] p {{color: #fff !important; font-weight: 600;}}
[data-testid="stToolbar"] button svg, [data-testid="stMainMenu"] svg {{color: #fff !important; fill: #fff;}}
[data-testid="stIconMaterial"], [data-testid="stIconMaterial"] * {{font-family: 'Material Symbols Rounded' !important;}}
[data-testid="stHeader"] [data-testid="stIconMaterial"] {{color: #fff !important;}}
[data-testid="stHeaderLogo"] {{height: 2.2rem; width: auto; max-width: 16rem;}}
.st-key-askbar {{position: fixed; top: 12px; right: 64px; z-index: 1000001; width: auto !important;}}
.st-key-askbar button {{background: #fff !important; color: #0F5E5A !important; border: none !important;
                        border-radius: 999px !important; font-weight: 600; padding: 4px 16px !important;
                        box-shadow: 0 2px 8px rgba(0,0,0,.18);}}
.st-key-askbar button p {{color: #0F5E5A !important; font-weight: 600;}}
@media (max-width: 640px) {{ .st-key-askbar {{top: auto; bottom: 18px; right: 18px;}} }}
[class*="st-key-hero"] button[role="radio"] {{background: rgba(255,255,255,.12) !important; color: #fff !important;
                                             border-color: rgba(255,255,255,.28) !important;}}
[class*="st-key-hero"] button[role="radio"] p {{color: #fff !important;}}
[class*="st-key-hero"] button[aria-checked="true"] {{background: #fff !important; border-color: #fff !important;}}
[class*="st-key-hero"] button[aria-checked="true"] p {{color: #0F5E5A !important; font-weight: 600;}}
[data-testid="stTab"] p {{color: rgba(255,255,255,.72) !important; font-weight: 500;}}
[data-testid="stTab"]:hover p {{color: #fff !important;}}
[data-testid="stTab"][aria-selected="true"] p {{color: #fff !important; font-weight: 700;}}
[data-testid="stTabs"] [role="tablist"] {{border-bottom-color: rgba(255,255,255,.2) !important;}}
.block-container {{padding-top: 4.6rem; padding-bottom: 3rem; max-width: 1320px;}}
[class*="st-key-card"] {{background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: 18px 20px 14px;
                        box-shadow: 0 1px 2px rgba(16,24,40,.05);}}
h1, h2, h3 {{letter-spacing: -0.02em; color: {INK};}}
.title {{font-size: 2rem; font-weight: 800; letter-spacing: -0.03em; color: #fff; margin: 0;}}
.subtitle {{color: rgba(255,255,255,.78); font-size: 0.95rem; margin-top: 2px;}}
.section {{font-size: 1.05rem; font-weight: 700; color: {INK}; margin: 0 0 2px 0;}}
.hint {{color: {MUTED}; font-size: 0.85rem; margin-bottom: 8px;}}
.kpi {{background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: 14px 18px; height: 100%;
       box-shadow: 0 1px 2px rgba(16,24,40,.05);}}
.kpi-label {{color: {MUTED}; font-size: 0.8rem; font-weight: 500;}}
.kpi-value {{color: {INK}; font-size: 1.7rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.25;}}
.kpi-sub {{color: {FAINT}; font-size: 0.8rem;}}
.dot {{display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px;}}
.chip {{display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.75rem; font-weight: 600;}}
.legend span {{margin-right: 14px; font-size: 0.8rem; color: {MUTED};}}
.dlist {{width: 100%; border-collapse: collapse;}}
.dlist td {{padding: 7px 4px; border-bottom: 1px solid #F2F4F7; font-size: 0.88rem; vertical-align: middle;}}
.dlist tr:last-child td {{border-bottom: none;}}
.dname {{font-weight: 600; color: {INK};}}
.dstate {{color: {FAINT}; font-size: 0.75rem;}}
.bar {{background: #F2F4F7; border-radius: 999px; height: 6px; width: 100%;}}
.bar > div {{height: 6px; border-radius: 999px;}}
.idx {{font-weight: 700; text-align: right; width: 34px; color: {INK};}}
.banner {{background: #FFFAEB; border: 1px solid #FEDF89; color: #93370D; border-radius: 10px; padding: 8px 12px;
          font-size: 0.85rem;}}
.flag {{display: inline-block; background: #ECFDF3; color: #067647; border-radius: 999px; padding: 2px 10px;
        font-size: 0.75rem; font-weight: 600;}}
.small {{color: {FAINT}; font-size: 0.78rem;}}
.tag {{display: inline-block; border-radius: 999px; padding: 1px 8px; font-size: 0.7rem; font-weight: 600;
       margin-right: 8px; vertical-align: 1px;}}
.tag-flash {{background: #FEE4E2; color: #B42318;}} .tag-flood {{background: #FEF0C7; color: #B54708;}}
.tag-rain {{background: #E0F2FE; color: #026AA2;}}
a.nf-lead, a.nf-item {{text-decoration: none !important; color: inherit !important; display: grid;}}
a.nf-lead {{grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); gap: 24px; align-items: center;
           padding-bottom: 18px; border-bottom: 1px solid {LINE};}}
.nf-lead-img {{width: 100%; aspect-ratio: 16 / 9; object-fit: cover; border-radius: 12px; background: #F2F4F7;}}
.nf-lead-head {{font-size: 1.45rem; font-weight: 700; line-height: 1.25; color: {INK}; margin: 8px 0;}}
a.nf-item {{grid-template-columns: 168px minmax(0, 1fr); gap: 18px; padding: 16px 0; border-bottom: 1px solid {LINE};}}
.nf-thumb {{width: 168px; height: 106px; object-fit: cover; border-radius: 10px; background: #F2F4F7;}}
.nf-tile {{display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 6px;
          background: #F2F4F7; color: {MUTED}; font-size: 0.72rem; font-weight: 600; text-align: center;
          padding: 6px;}}
.nf-tile img {{width: 32px; height: 32px; border-radius: 6px;}}
.nf-meta {{color: {MUTED}; font-size: 0.78rem;}}
.nf-meta b {{color: #344054; font-weight: 600;}}
.nf-head {{font-size: 1.04rem; font-weight: 650; line-height: 1.35; color: {INK}; margin: 5px 0 4px;}}
a.nf-item:hover .nf-head, a.nf-lead:hover .nf-lead-head {{text-decoration: underline;}}
.nf-sum {{color: #475467; font-size: 0.88rem; line-height: 1.45; display: -webkit-box; -webkit-line-clamp: 2;
         -webkit-box-orient: vertical; overflow: hidden;}}
.nf-more {{margin-top: 22px;}}
.nf-more h4 {{font-size: 0.8rem; text-transform: uppercase; letter-spacing: .06em; color: {MUTED}; margin: 0 0 4px;}}
a.nf-line {{display: block; padding: 10px 0; border-bottom: 1px solid {LINE}; text-decoration: none !important;
           color: inherit !important; line-height: 1.45;}}
.nf-line-head {{font-weight: 600; color: {INK}; font-size: 0.93rem;}}
a.nf-line:hover .nf-line-head {{text-decoration: underline;}}
.nf-side h4 {{font-size: 0.8rem; text-transform: uppercase; letter-spacing: .06em; color: {MUTED}; margin: 0 0 8px;}}
.nf-chip {{display: inline-block; border: 1px solid {LINE}; border-radius: 999px; padding: 3px 10px;
          font-size: 0.8rem; margin: 0 6px 6px 0; color: #344054;}}
.nf-stat {{display: flex; justify-content: space-between; padding: 6px 0; border-bottom: 1px solid {LINE};
          font-size: 0.88rem;}}
@media (max-width: 640px) {{
  a.nf-lead {{grid-template-columns: 1fr; gap: 12px;}}
  .nf-lead-head {{font-size: 1.2rem;}}
  a.nf-item {{grid-template-columns: 104px minmax(0, 1fr); gap: 12px; padding: 12px 0;}}
  .nf-thumb {{width: 104px; height: 78px;}}
  .nf-head {{font-size: 0.95rem;}}
  .nf-sum {{display: none;}}
}}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------------------ helpers
def title(text, sub=None):
    st.markdown(f'<div class="title">{text}</div>' + (f'<div class="subtitle">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


def section(text, hint=None):
    st.markdown(f'<div class="section">{text}</div>' + (f'<div class="hint">{hint}</div>' if hint else ""),
                unsafe_allow_html=True)


def kpis(items):
    """Number tiles in a CSS grid: four across on desktop, two on a phone."""
    tiles = "".join(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
                    f'<div class="kpi-sub">{sub}</div></div>' for label, value, sub in items)
    st.markdown(f'<div class="kpi-grid" style="--n:{len(items)}">{tiles}</div>', unsafe_allow_html=True)


def chip(level):
    return (f'<span class="chip" style="background:{LEVEL_TINT[level]};color:{LEVEL_COLOR[level]}">'
            f'<span class="dot" style="background:{LEVEL_COLOR[level]}"></span>{level}</span>')


def legend():
    return '<div class="legend">' + "".join(
        f'<span><span class="dot" style="background:{LEVEL_COLOR[l]}"></span>{l}</span>' for l in LEVELS) + "</div>"


def card(key):
    return st.container(border=False, key=f"card-{key}")


def chart(fig, **kw):
    fig.update_layout(paper_bgcolor="white", plot_bgcolor="white", legend_title_text="",
                      font=dict(family="Inter, Segoe UI, sans-serif", color=INK, size=13))
    st.plotly_chart(fig, width="stretch", config=PC, theme=None, **kw)


def district_list(df):
    rows = []
    for _, r in df.sort_values("index", ascending=False).iterrows():
        rows.append(f'<tr><td><div class="dname">{r.district}</div><div class="dstate">{r.state}</div></td>'
                    f'<td style="width:96px">{chip(r.level)}</td>'
                    f'<td style="width:34%"><div class="bar"><div style="width:{r["index"]:.0f}%;'
                    f'background:{LEVEL_COLOR[r.level]}"></div></div></td>'
                    f'<td class="idx">{int(r["index"])}</td></tr>')
    st.markdown(f'<table class="dlist">{"".join(rows)}</table>', unsafe_allow_html=True)


def risk_map(df, height=560, zoom=6.35):
    chance = calibrated(df.p, df.region, T["calibration_map"]) if "p" in df else pd.Series(np.nan, index=df.index)
    df = df.assign(level=pd.Categorical(df.level, LEVELS), risk=np.floor(df["index"]).astype(int),
                   chance=(chance * 100).round(0).map(lambda v: "-" if pd.isna(v) else f"{v:.0f}%"))
    fig = px.choropleth_map(df, geojson=DISTRICTS, locations="unit_id", featureidkey="properties.unit_id",
                            color="level", color_discrete_map=LEVEL_COLOR, category_orders={"level": LEVELS},
                            hover_name="district", labels={"chance": "chance of flood"},
                            hover_data={"unit_id": False, "level": True, "risk": True, "chance": True},
                            map_style="carto-positron", zoom=zoom, center={"lat": 4.45, "lon": 102.2},
                            opacity=0.78, height=height)
    fig.update_traces(marker_line_color="white", marker_line_width=1.2)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    return fig


def level_bands(fig):
    for lo, hi, l in [(0, 25, "Normal"), (25, 50, "Alert"), (50, 75, "Warning"), (75, 100, "Danger")]:
        fig.add_hrect(y0=lo, y1=hi, fillcolor=LEVEL_TINT[l], line_width=0, layer="below")
    fig.update_yaxes(range=[0, 100], tickvals=[0, 25, 50, 75, 100], showgrid=False)
    return fig


def rain_river(s, height=300):
    fig = go.Figure()
    fig.add_bar(x=s.date, y=s.rain_mm, name="Rain (mm)", marker_color="#99C9C4", marker_line_width=0)
    fig.add_scatter(x=s.date, y=s.discharge_m3s, name="River flow (m³/s)", yaxis="y2",
                    line=dict(color=ACCENT_2, width=2.4))
    fig.update_layout(height=height, title="Rain and river flow", legend=dict(orientation="h", y=1.12, x=1, xanchor="right"),
                      yaxis=dict(title="mm"), yaxis2=dict(title="m³/s", overlaying="y", side="right", showgrid=False),
                      bargap=0.25)
    return fig


# ------------------------------------------------------------------------------ data
def simplify(geo, nd=3):
    def rnd(c):
        return [rnd(x) for x in c] if isinstance(c[0], list) else [round(c[0], nd), round(c[1], nd)]
    for f in geo["features"]:
        f["geometry"]["coordinates"] = rnd(f["geometry"]["coordinates"])
    return geo


@st.cache_data
def load():
    pred = pd.read_csv(APP / "predictions.csv", parse_dates=["date"])
    t = {n: pd.read_csv(APP / f"{n}.csv") for n in
         ("cv_metrics", "backtest_metrics", "backtest_events", "generalisation_metrics", "feature_importance",
          "flood_events", "unit_static")}
    for n in ("ablation_metrics", "significance", "calibration", "early_warning", "label_review", "calibration_map",
              "rain_comparison", "feature_set_comparison", "feature_set_significance", "recent_flood_reports"):  # optional: later scripts
        f = APP / f"{n}.csv"
        t[n] = pd.read_csv(f) if f.exists() else pd.DataFrame()
    cfg = json.loads((APP / "model_config.json").read_text())
    districts = simplify(json.loads((APP / "districts.geojson").read_text()))
    thr = pred.region.map(cfg["thresholds"]["xgboost"])
    pred["p"] = pred.p_xgboost
    pred["index"] = risk_index(pred.p, thr)
    pred["level"] = risk_level(pred.p, thr)
    pred["chance"] = calibrated(pred.p, pred.region, t["calibration_map"])
    for n in ("jps_river_status", "flood_news_candidates"):
        f = APP / f"{n}.csv"
        t[n] = pd.read_csv(f) if f.exists() else pd.DataFrame()
    f = APP / "daily_since_2025.csv"                 # written twice a day by daily_update.py (GitHub Action)
    daily = pd.read_csv(f, parse_dates=["date"]) if f.exists() else pd.DataFrame()
    if not daily.empty:
        daily["chance"] = calibrated(daily.p, daily.region, t["calibration_map"])
        daily["split"] = "after_2024"
    t["daily"] = daily
    s = APP / "daily_update_status.json"
    t["daily_status"] = json.loads(s.read_text()) if s.exists() else {}
    return pred, t, cfg, districts


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def calibrated(p, region, table):
    """Calibrated chance of a flood next day (isotonic map fitted on out-of-fold predictions, per coast)."""
    if table is None or table.empty:
        return pd.Series(np.nan, index=p.index)
    out = pd.Series(np.nan, index=p.index)
    for reg, g in table.groupby("region"):
        m = region.values == reg
        out[m] = np.interp(p[m], g.p_raw, g.p_calibrated)
    return out


@st.cache_data(ttl=1800, show_spinner=False)
def met_warnings():
    """Active MetMalaysia warnings (data.gov.my); None if the service is unreachable."""
    try:
        return official.warnings()
    except Exception:
        return None


@st.cache_data(ttl=900, show_spinner=False)
def river_now():
    """Live JPS Public Infobanjir river levels for the study districts (refreshed every 15 minutes); None if the
    site is unreachable."""
    try:
        lv = official.river_levels()
        return lv, official.river_summary(lv), pd.Timestamp.now(tz="Asia/Kuala_Lumpur").strftime("%d %b, %H:%M")
    except Exception:
        return None


NEWS_COLS = ["headline", "outlet", "published", "link", "image", "summary", "site", "kind", "unit_id", "unit_ids",
             "state"]


def flood_news(wait=True):
    """Live flood, flash-flood and heavy-rain stories for the study area. news.py refreshes them in a background
    thread every 20 minutes, so this returns at once (except for the very first visit after the app starts)."""
    try:
        f, _ = news.get_feed(wait=wait)
    except Exception:
        return None
    return None if f is None else f.reindex(columns=NEWS_COLS)


if not hasattr(news, "get_feed"):    # Streamlit Cloud can keep an older news.py in memory after a redeploy
    import importlib
    news = importlib.reload(news)
news.start_background()          # begin collecting the news as soon as the app starts, whatever page is opened


NEWS_TAG = {"Flash flood": "flash", "Flood": "flood", "Heavy rain": "rain"}


def _ago(t):
    now = pd.Timestamp.now(tz="Asia/Kuala_Lumpur").tz_localize(None)
    m = max(0, int((now - t).total_seconds() // 60))
    return "just now" if m < 2 else f"{m} min ago" if m < 60 else f"{m // 60} h ago" if m < 24 * 60 else f"{t:%d %b, %H:%M}"


def _place(r):
    names = PRED.drop_duplicates("unit_id").set_index("unit_id").district
    if isinstance(r.unit_ids, str) and r.unit_ids:
        return ", ".join(names.get(u, u) for u in r.unit_ids.split(";"))
    return r.state if isinstance(r.state, str) else ""


def _picture(r, cls):
    """The story's photo, or the outlet's logo on a plain tile when the feed has no photo."""
    import html as _h
    import re as _re
    if isinstance(r.image, str) and r.image:
        return f'<img class="{cls}" src="{_h.escape(r.image)}" alt="" loading="lazy" referrerpolicy="no-referrer">'
    dom = _re.sub(r"^https?://(www\.)?", "", str(r.site or "")).split("/")[0]
    logo = (f'<img src="https://www.google.com/s2/favicons?domain={_h.escape(dom)}&sz=64" alt="" loading="lazy">'
            if dom else "")
    return f'<div class="{cls} nf-tile">{logo}<span>{_h.escape(r.outlet)}</span></div>'


def _headline(r):
    """Compact text row for a story without a photo."""
    import html as _h
    place = _place(r)
    return (f'<a class="nf-line" href="{_h.escape(str(r.link))}" target="_blank" rel="noopener">'
            f'<span class="tag tag-{NEWS_TAG[r.kind]}">{r.kind}</span><span class="nf-line-head">'
            f'{_h.escape(r.headline)}</span><span class="nf-meta"> · {_h.escape(r.outlet)} · {_ago(r.published)}'
            f'{" · " + _h.escape(place) if place else ""}</span></a>')


def _story(r, lead=False):
    import html as _h
    link = _h.escape(str(r.link))
    place = _place(r)
    meta = (f'<span class="tag tag-{NEWS_TAG[r.kind]}">{r.kind}</span><b>{_h.escape(r.outlet)}</b> · {_ago(r.published)}'
            + (f' · {_h.escape(place)}' if place else ""))
    summary = f'<div class="nf-sum">{_h.escape(r.summary)}</div>' if isinstance(r.summary, str) and r.summary else ""
    if lead:
        return (f'<a class="nf-lead" href="{link}" target="_blank" rel="noopener">{_picture(r, "nf-lead-img")}'
                f'<div><div class="nf-meta">{meta}</div><div class="nf-lead-head">{_h.escape(r.headline)}</div>'
                f'{summary}</div></a>')
    return (f'<a class="nf-item" href="{link}" target="_blank" rel="noopener">{_picture(r, "nf-thumb")}'
            f'<div><div class="nf-meta">{meta}</div><div class="nf-head">{_h.escape(r.headline)}</div>{summary}</div></a>')


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def met_forecasts_all():
    try:
        return official.forecasts_all(PRED.drop_duplicates("district").district.tolist())
    except Exception:
        return {}


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def met_forecast(district):
    try:
        return official.forecast(district)
    except Exception:
        return None


@st.cache_data(ttl=1800, show_spinner="Loading the latest forecast…")
def live_outlook():
    """Cached for 30 minutes, failures included, so a busy weather API does not slow every visit."""
    try:
        f = build_outlook()
        return f, f.attrs
    except Exception as e:
        return None, str(e)


PRED, T, CFG, DISTRICTS = load()
STATE = PRED.drop_duplicates("unit_id").set_index("unit_id").state
# 2010-2024 (model evaluation data) followed by the daily 2025+ data: used where users pick a date, never for metrics
HIST = pd.concat([PRED, T["daily"]], ignore_index=True) if len(T["daily"]) else PRED
CV = T["cv_metrics"][T["cv_metrics"].fold.astype(str) == "pooled"].set_index(["region", "model"])


# ============================================================================== pages
def page_dashboard():
    f, meta = live_outlook()
    live_ok = f is not None
    head, ctl = st.columns([3, 2], vertical_alignment="bottom")
    with head:
        title("Flood Risk Outlook", "Next-day flood risk for 17 districts in Kelantan, Terengganu and the Klang Valley")
    with ctl:
        mode = st.segmented_control("View", ["Live", "Past date"], default="Live" if live_ok else "Past date",
                                    label_visibility="collapsed", key="hero-view") or ("Live" if live_ok else "Past date")
    if mode == "Live" and not live_ok:
        st.markdown('<div class="banner">Live weather feed is busy right now. Showing a past date instead.</div>',
                    unsafe_allow_html=True)
        mode = "Past date"

    if mode == "Live":
        day = st.segmented_control("Day", ["Tomorrow", "Day after"], default="Tomorrow",
                                   label_visibility="collapsed", key="hero-day") or "Tomorrow"
        base = meta["today"] + pd.Timedelta(days=0 if day == "Tomorrow" else 1)
        cur = f[f.date == base].copy()
        hist = f.copy()
        stamp = f"Risk for {(base + pd.Timedelta(days=1)):%a %d %b %Y} · updated {meta['fetched']}"
    else:
        c1, c2 = st.columns([1, 3], vertical_alignment="center")
        day = c1.date_input("Date", value=pd.Timestamp("2021-12-17"), min_value=HIST.date.min(),
                            max_value=HIST.date.max(), label_visibility="collapsed")
        cur = HIST[HIST.date == pd.Timestamp(day)].copy()
        hist = HIST
        base = pd.Timestamp(day)
        stamp = f"Risk for {(base + pd.Timedelta(days=1)):%a %d %b %Y}"
        if base.year >= 2025:
            st_ = T["daily_status"]
            c2.markdown(f'<div class="small">From 2025: observed rain and river flow, updated twice a day'
                        f'{" (last " + st_["last_run"] + ")" if st_.get("last_run") else ""}. Flood marks come from '
                        f'dated reports and JKM relief centres.</div>', unsafe_allow_html=True)
    cur["state"] = cur.unit_id.map(STATE)
    cur["flow"] = cur.discharge_ratio_to_median

    counts = cur.level.value_counts().reindex(LEVELS, fill_value=0)
    wet = cur.loc[cur.rain_7d_mm.idxmax()]
    kpis([("Danger", f'<span style="color:{LEVEL_COLOR["Danger"]}">{counts["Danger"]}</span>', "districts"),
          ("Warning", f'<span style="color:{LEVEL_COLOR["Warning"]}">{counts["Warning"]}</span>', "districts"),
          ("Wettest week", f"{wet.rain_7d_mm:.0f} mm", wet.district),
          ("Rivers running high", int((cur.flow >= 2).sum()), "at twice normal flow or more")])
    st.write("")
    if mode == "Live":
        warn = met_warnings()
        if warn is not None and len(warn):
            with st.expander(f"MetMalaysia: {len(warn)} active warning{'s' * (len(warn) > 1)} for Kelantan, "
                             "Terengganu, Selangor or Kuala Lumpur", expanded=False):
                for _, w in warn.iterrows():
                    st.markdown(f'<div class="alert"><b>{w.title}</b><div class="meta">Issued {w.issued:%d %b %H:%M} · '
                                f'valid until {w.valid_to:%d %b %H:%M}</div><div style="font-size:.85rem;margin-top:4px">'
                                f'{w.text[:420]}{"…" if len(w.text) > 420 else ""}</div></div>', unsafe_allow_html=True)
                st.caption("Official warnings from MetMalaysia via data.gov.my, shown as published.")
        elif warn is not None:
            st.markdown('<div class="small">MetMalaysia: no active warnings for the study states.</div>',
                        unsafe_allow_html=True)
        rv = river_now()
        if rv is not None:
            lv, sm, when = rv
            hi = lv[lv.status.isin(["Alert", "Warning", "Danger"])].copy()
            if len(hi):
                hi["rank"] = hi.status.map({"Alert": 1, "Warning": 2, "Danger": 3})
                hi = hi.sort_values(["rank", "to_danger_m"], ascending=[False, True])
                dmap = PRED.drop_duplicates("unit_id").set_index("unit_id").district
                worst = hi.status.iloc[0]
                with st.expander(f"JPS river levels: {len(hi)} station{'s' * (len(hi) > 1)} at Alert or above "
                                 f"(highest: {worst}) · {when}", expanded=worst == "Danger"):
                    st.dataframe(hi.assign(District=hi.unit_id.map(dmap), Updated=hi.updated.dt.strftime("%d %b %H:%M"))
                                 [["District", "station", "status", "level_m", "danger_m", "Updated"]]
                                 .rename(columns={"station": "Station", "status": "Level", "level_m": "Water level (m)",
                                                  "danger_m": "Danger level (m)"}),
                                 hide_index=True, width="stretch")
                    st.caption("Official water levels from JPS Public Infobanjir (publicinfobanjir.water.gov.my), "
                               "checked every 15 minutes. Levels use JPS thresholds, separate from the model's risk.")
            else:
                st.markdown(f'<div class="small">JPS river levels: all {int(sm.stations.sum())} reporting stations in '
                            f'the study districts are Normal ({when}).</div>', unsafe_allow_html=True)
        st.write("")

    left, right = st.columns([7, 5], gap="medium")
    with left, card("map"):
        st.markdown(f'<div class="section">Risk map</div><div class="hint">{stamp}</div>{legend()}',
                    unsafe_allow_html=True)
        chart(risk_map(cur, height=540))
    with right, card("list"):
        section("Districts", "Risk index 0–100. 50 = the model's alarm point.")
        district_list(cur)

    st.write("")
    with card("detail"):
        names = cur.sort_values("index", ascending=False).district.tolist()
        dn = st.selectbox("District", names, index=0)
        if mode == "Live":
            fc = met_forecast(dn)
            if fc is not None and len(fc):
                tiles = "".join(f'<div class="fc" title="{r.summary} {r.when}"><div class="d">{r.date:%a %d}</div>'
                                f'<div class="s">{r.summary}</div><div class="t">{r.tmin}–{r.tmax}°C</div></div>'
                                for _, r in fc.head(7).iterrows())
                st.markdown(f'<div class="section" style="font-size:.95rem">MetMalaysia forecast, {dn}</div>'
                            f'<div class="fc-grid">{tiles}</div>', unsafe_allow_html=True)
            rv = river_now()
            if rv is not None:
                u = cur.loc[cur.district == dn, "unit_id"].iloc[0]
                s_ = rv[0][rv[0].unit_id == u].sort_values("to_danger_m")
                if len(s_):
                    with st.expander(f"JPS river stations in {dn} ({len(s_)})"):
                        st.dataframe(s_.assign(Updated=s_.updated.dt.strftime("%d %b %H:%M"))
                                     [["station", "river", "status", "level_m", "alert_m", "warning_m", "danger_m",
                                       "Updated"]]
                                     .rename(columns={"station": "Station", "river": "River", "status": "Level",
                                                      "level_m": "Now (m)", "alert_m": "Alert", "warning_m": "Warning",
                                                      "danger_m": "Danger"}),
                                     hide_index=True, width="stretch")
        s = hist[(hist.district == dn) & hist.date.between(base - pd.Timedelta(days=60), base + pd.Timedelta(days=2))]
        a, b = st.columns(2, gap="medium")
        with a:
            chart(rain_river(s))
        with b:
            fig = go.Figure(go.Scatter(x=s.date, y=s["index"], mode="lines", line=dict(color=INK, width=2.4),
                                       fill="tozeroy", fillcolor="rgba(16,24,40,0.05)", name="Risk"))
            if "flood_next_day" in s:
                fl = s[s.flood_next_day == 1]
                fig.add_scatter(x=fl.date, y=fl["index"], mode="markers", name="Flood reported next day",
                                marker=dict(color=LEVEL_COLOR["Danger"], size=8, line=dict(color="white", width=1)))
            fig.add_vline(x=base, line_color=FAINT, line_dash="dot")
            fig.update_layout(height=300, title="Risk index", showlegend="flood_next_day" in s,
                              legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
            chart(level_bands(fig))
    st.markdown('<div class="small" style="margin-top:14px">Research prototype, not an official warning. '
                'Official flood information: publicinfobanjir.water.gov.my</div>', unsafe_allow_html=True)


def page_events():
    title("Flood events", "Replay of two major floods. Both were kept out of training.")
    ev = st.segmented_control("Event", list(EVENTS), default=list(EVENTS)[0], label_visibility="collapsed",
                              key="hero-event") \
        or list(EVENTS)[0]
    split, a, z, focus = EVENTS[ev]
    win = PRED[(PRED.split == split) & PRED.date.between(a, z)].copy()
    bm = T["backtest_metrics"].query("scheme == @split and model == 'xgboost'").set_index("region")
    be = T["backtest_events"].query("scheme == @split and model == 'xgboost' and region == @focus")
    rule = T["backtest_events"].query("scheme == @split and model == 'rain_threshold' and region == @focus")
    kpis([("Flooded districts", len(be), REGION_NAMES[focus]),
          ("Caught by the model", f"{int(be.detected.sum())} of {len(be)}",
           f"rainfall rule: {int(rule.detected.sum())} of {len(rule)}"),
          ("Flood days flagged", f"{bm.loc[focus, 'recall']:.0%}", "of all reported flood days"),
          ("Alarms that were right", f"{bm.loc[focus, 'precision']:.0%}", f"{int(bm.loc['all', 'fp'])} false alarm days")])
    st.write("")

    left, right = st.columns([5, 7], gap="medium")
    with left, card("anim"):
        st.markdown(f'<div class="section">Day by day</div><div class="hint">Press play</div>{legend()}',
                    unsafe_allow_html=True)
        # one trace whose colour value changes per frame (px animation drops colour categories missing on day 1)
        code = {l: i for i, l in enumerate(LEVELS)}
        days = sorted(win.date.unique())

        def layer(d):
            s = win[win.date == d].sort_values("unit_id")
            return go.Choroplethmap(geojson=DISTRICTS, locations=s.unit_id, featureidkey="properties.unit_id",
                                    z=s.level.map(code), zmin=-0.5, zmax=3.5, colorscale=LEVEL_SCALE, showscale=False,
                                    marker=dict(opacity=0.8, line=dict(color="white", width=1)),
                                    customdata=np.c_[s.district, s.level, np.floor(s["index"]).astype(int)],
                                    hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} · risk %{customdata[2]}"
                                                  "<extra></extra>")
        lab = [pd.Timestamp(d).strftime("%d %b") for d in days]
        fig = go.Figure(layer(days[0]), frames=[go.Frame(data=[layer(d)], name=n) for d, n in zip(days, lab)])
        step = lambda n: dict(method="animate", label=n, args=[[n], dict(mode="immediate", frame=dict(duration=0, redraw=True))])
        fig.update_layout(
            height=520, margin=dict(l=0, r=0, t=0, b=0),
            map=dict(style="carto-positron", zoom=6.4 if focus == "east_coast" else 8.2,
                     center=dict(lat=5.4, lon=102.5) if focus == "east_coast" else dict(lat=3.0, lon=101.6)),
            updatemenus=[dict(type="buttons", showactive=False, x=0.02, y=0.06, xanchor="left", direction="left",
                              bgcolor="white", bordercolor=LINE,
                              buttons=[dict(label="Play", method="animate",
                                            args=[None, dict(frame=dict(duration=450, redraw=True), fromcurrent=True)]),
                                       dict(label="Pause", method="animate",
                                            args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])],
            sliders=[dict(active=0, x=0.2, len=0.78, y=0.06, pad=dict(t=0), bgcolor="#F2F4F7",
                          currentvalue=dict(prefix="", font=dict(size=13, color=INK)), steps=[step(n) for n in lab])])
        chart(fig)
    with right, card("timeline"):
        section("Every district, every day", "Colour = model risk level. Black dot = flood reported the next day.")
        order = (win.groupby(["region", "district"])["index"].max().reset_index()
                 .sort_values(["region", "index"], ascending=[focus != "east_coast", True]).district.tolist())
        code = {l: i for i, l in enumerate(LEVELS)}
        piv = win.pivot(index="district", columns="date", values="level").reindex(order).replace(code)
        fig = go.Figure(go.Heatmap(z=piv.values.astype(float), x=piv.columns, y=piv.index, zmin=-0.5, zmax=3.5,
                                   colorscale=LEVEL_SCALE, showscale=False, xgap=1, ygap=1,
                                   customdata=np.array(LEVELS, dtype=object)[piv.values.astype(int)],
                                   hovertemplate="%{y}<br>%{x|%d %b}: %{customdata}<extra></extra>"))
        fl = win[win.flood_next_day == 1]
        fig.add_scatter(x=fl.date, y=fl.district, mode="markers", marker=dict(color=INK, size=5), hoverinfo="skip",
                        showlegend=False)
        fig.update_layout(height=520, margin=dict(l=8, r=8, t=8, b=8), yaxis=dict(showgrid=False),
                          xaxis=dict(tickformat="%d %b"))
        chart(fig)

    st.write("")
    with card("table"):
        section("District results")
        tb = be.assign(caught=np.where(be.detected, "Yes", "No"), before=np.where(be.onset_alarm, "Yes", "No"),
                       peak=(be.max_prob * 100).round(0))
        st.dataframe(tb[["district", "flood_days", "caught", "days_alarmed", "before"]]
                     .rename(columns={"district": "District", "flood_days": "Flood days", "caught": "Caught",
                                      "days_alarmed": "Days flagged", "before": "Flagged before day 1"}),
                     hide_index=True, width="stretch")

    rec = T.get("recent_flood_reports")
    if rec is not None and not rec.empty:
        st.write("")
        with card("recent"):
            section("Recent floods, 2025–2026",
                    "Dated news and official reports for the study districts. Kept for reference only; "
                    "the model was not trained on them.")
            r = rec.sort_values("start_date", ascending=False).assign(
                dates=lambda x: x.report_dates.astype(str).apply(
                    lambda s: ", ".join(f"{pd.Timestamp(d):%d %b %Y}" for d in s.split(";"))))
            st.dataframe(r[["dates", "district", "state", "notes", "source", "source_url"]]
                         .rename(columns={"dates": "Reported flooded", "district": "District", "state": "State",
                                          "notes": "Type", "source": "Report", "source_url": "Link"}),
                         hide_index=True, width="stretch",
                         column_config={"Link": st.column_config.LinkColumn("Link", display_text="Open")})

    jps, news = T.get("jps_river_status"), T.get("flood_news_candidates")
    if (jps is not None and len(jps)) or (news is not None and len(news)):
        st.write("")
        a, b = st.columns(2, gap="medium")
        with a, card("jps"):
            section("High river levels (JPS)", "Study districts where a JPS station reached Alert or above, "
                                               "logged twice a day from JPS Public Infobanjir.")
            j = jps[jps.alert_or_above > 0] if len(jps) else jps
            if len(jps):
                st.markdown(f'<div class="small">Logging since {jps.date.min()}; last check {jps.checked_at.max()} '
                            'MYT.</div>', unsafe_allow_html=True)
            if len(j):
                st.dataframe(j.sort_values("checked_at", ascending=False)
                             [["checked_at", "district", "worst", "stations_at_alert_or_above"]]
                             .rename(columns={"checked_at": "Checked", "district": "District", "worst": "Highest level",
                                              "stations_at_alert_or_above": "Stations"}),
                             hide_index=True, width="stretch", height=260)
            else:
                st.markdown("No station in the study districts has reached Alert since logging began.")
        with b, card("news"):
            section("Flood news to review", "Collected automatically from news headlines. Unconfirmed until "
                                            "checked and added to the list above.")
            if news is not None and len(news):
                st.dataframe(news.head(60)[["published", "district", "headline", "outlet", "link"]]
                             .assign(published=lambda x: x.published.astype(str).str[:10])
                             .rename(columns={"published": "Date", "district": "District", "headline": "Headline",
                                              "outlet": "Outlet", "link": "Link"}),
                             hide_index=True, width="stretch", height=260,
                             column_config={"Link": st.column_config.LinkColumn("Link", display_text="Open")})


def page_results():
    title("Model results", "How well the model predicts floods, and what drives its predictions")
    t1, t2, t5, t6, t3, t4 = st.tabs(["Accuracy", "Fair testing", "Reliability", "Early warning", "Flood drivers",
                                      "Full tables"])
    sig = T["significance"]
    pooled = T["cv_metrics"][T["cv_metrics"].fold.astype(str) == "pooled"].copy()
    pooled["Model"] = pooled.model.map(MODEL_NAMES)
    x = CV.loc[("east_coast", "xgboost")]
    with t1:
        kpis([("Flood days caught", f"{x.recall:.0%}", "east coast, XGBoost"),
              ("Alarms that were right", f"{x.precision:.0%}", "east coast, XGBoost"),
              ("Better than chance", f"{x.pr_auc / (x.positives / x.n):.0f}×", "precision-recall vs base rate"),
              ("Flood events caught", f"{int(x.events_detected)} of {int(x.events)}", "east coast, any day of event")])
        st.write("")
        a, b = st.columns(2, gap="medium")
        p_rule = (sig[(sig.region == "east_coast") & (sig.model == "rain_threshold")].p_value_f1.iloc[0]
                  if not sig.empty else 0)
        east_title = ("East coast: machine learning wins" if p_rule < 0.05 else
                      "East coast: XGBoost leads, the rainfall rule is close")
        for col, reg, ttl in [(a, "east_coast", east_title),
                              (b, "west_coast", "West coast: no method works well yet")]:
            with col, card(f"acc-{reg}"):
                s = pooled[pooled.region == reg].sort_values("f1")
                ci = sig[sig.region == reg].set_index("model") if not sig.empty else None
                err = dict(type="data", symmetric=False, color=FAINT, thickness=1.2, width=4,
                           array=[ci.loc[m, "f1_hi"] - f for m, f in zip(s.model, s.f1)],
                           arrayminus=[f - ci.loc[m, "f1_lo"] for m, f in zip(s.model, s.f1)]) if ci is not None else None
                fig = go.Figure(go.Bar(x=s.f1, y=s.Model, orientation="h", text=s.f1.map(lambda v: f"{v:.2f}"),
                                       textposition="inside", insidetextanchor="end", error_x=err,
                                       textfont=dict(color="white"),
                                       marker_color=[ACCENT if m == "XGBoost" else "#98A2B3" for m in s.Model]))
                fig.update_layout(title=ttl, height=280, xaxis=dict(range=[0, 0.75], title="F1 score (flood days)"),
                                  yaxis=dict(showgrid=False))
                chart(fig)
        if not sig.empty:
            r = sig[(sig.region == "east_coast") & (sig.model == "rain_threshold")].iloc[0]
            f = sig[(sig.region == "east_coast") & (sig.model == "random_forest")].iloc[0]
            st.markdown(
                f'<div class="small">Lines show 95% confidence ranges. East coast: XGBoost beats '
                f'Random Forest by {f.xgb_minus_model_f1:+.2f} F1 (p = {f.p_value_f1:.3f}) and the rainfall rule by '
                f'{r.xgb_minus_model_f1:+.2f} (range {r.diff_lo:+.2f} to {r.diff_hi:+.2f}, one-sided p = {r.p_value_f1:.3f}), '
                + ('a statistically significant gain. ' if r.p_value_f1 < 0.05 else
                   'which is not statistically significant: the rainfall rule is a strong baseline here. ')
                + 'F1 combines floods caught and alarms that were right (1 = perfect), scored on years the model did '
                'not train on.</div>', unsafe_allow_html=True)

    with t5:
        cal = T["calibration"]
        if cal.empty:
            st.caption("Run evaluate_extra.py to add this page.")
        else:
            a, b = st.columns([3, 2], gap="medium")
            with a, card("cal"):
                c = cal[(cal.region == "east_coast") & cal.model.isin(["xgboost", "xgboost_cal"])]
                fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=FAINT, dash="dot"),
                                           name="Perfectly reliable"))
                for m, nm, colr in [("xgboost", "Raw model", "#98A2B3"), ("xgboost_cal", "Calibrated", ACCENT)]:
                    s = c[c.model == m]
                    fig.add_scatter(x=s.mean_predicted, y=s.observed_rate, mode="lines+markers", name=nm,
                                    line=dict(color=colr, width=2.5), marker=dict(size=7 + 0 * s.days),
                                    customdata=s.days, hovertemplate="said %{x:.0%}, happened %{y:.0%} (%{customdata} days)")
                fig.update_layout(title="Does a 70% chance mean 70%?", height=400,
                                  xaxis=dict(title="Predicted chance of flood", tickformat=".0%", range=[0, 1]),
                                  yaxis=dict(title="How often a flood happened", tickformat=".0%", range=[0, 1]),
                                  legend=dict(orientation="h", y=1.1, x=1, xanchor="right"))
                chart(fig)
            with b, card("brier"):
                section("Calibration in numbers", "Brier skill: above 0 beats always guessing the average rate")
                bs = cal.drop_duplicates(["region", "model"])
                bs = bs[bs.model.isin(["xgboost", "xgboost_cal"])].assign(
                    Region=lambda x: x.region.map(REGION_NAMES),
                    Version=lambda x: x.model.map({"xgboost": "Raw", "xgboost_cal": "Calibrated"}))
                st.dataframe(bs[["Region", "Version", "brier_skill"]].rename(columns={"brier_skill": "Brier skill"})
                             .round(3), hide_index=True, width="stretch")
                st.markdown('<div class="small">The raw model is overconfident because rare floods were up-weighted '
                            'in training. The "chance of flood" on the maps uses the calibrated version. Alarms and the '
                            'risk index are unaffected.</div>', unsafe_allow_html=True)

    with t6:
        ew = T["early_warning"]
        if ew.empty:
            st.caption("Run early_warning.py to add this page.")
        else:
            with card("ew"):
                section("Can the model warn before a flood starts?",
                        "Share of flood events with an alarm in the 3 days before the first reported flood day")
                e = ew[ew.scope.str.startswith("Training")].assign(Region=lambda x: x.region.map(REGION_NAMES))
                fig = px.bar(e, x="Region", y="share_warned", color="model", barmode="group", height=340,
                             text=e.share_warned.map(lambda v: f"{v:.0%}"),
                             color_discrete_sequence=[ACCENT, "#14B8A6"],
                             labels={"share_warned": "Events warned before onset", "Region": "", "model": ""})
                fig.update_layout(yaxis=dict(tickformat=".0%", range=[0, 0.6]), legend=dict(orientation="h", y=1.12))
                chart(fig)
                st.dataframe(ew.assign(Region=ew.region.map(REGION_NAMES))[
                    ["model", "scope", "Region", "events", "warned_before_onset", "mean_lead_days",
                     "false_alarms_per_district_year"]]
                    .rename(columns={"model": "Model", "scope": "Period", "events": "Events",
                                     "warned_before_onset": "Warned before onset", "mean_lead_days": "Avg lead (days)",
                                     "false_alarms_per_district_year": "False alarms per district-year"}).round(2),
                    hide_index=True, width="stretch")
                nd = ew[(ew.model == "Next-day model") & ew.scope.str.startswith("Training") & (ew.region == "east_coast")]
                tw = ew[(ew.model != "Next-day model") & ew.scope.str.startswith("Training") & (ew.region == "east_coast")]
                bt = ew[~ew.scope.str.startswith("Training")]
                if len(nd) and len(tw):
                    n, w3 = nd.iloc[0], tw.iloc[0]
                    st.markdown(
                        f'<div class="small">The next-day model warns before the first reported flood day for '
                        f'{n.share_warned:.0%} of east-coast floods, about {n.mean_lead_days:.0f} days ahead. Training '
                        f'on "flood within 3 days" gives {w3.share_warned:.0%}, so it does not help. In the two backtests, '
                        f'{int(bt.warned_before_onset.sum())} of {int(bt.events.sum())} district-events (both models '
                        'combined) were warned before onset: news reports often begin after rivers have already '
                        'flooded, which limits how early an alarm can count.</div>', unsafe_allow_html=True)

    with t2, card("fair"):
        gm, bt = T["generalisation_metrics"], T["backtest_metrics"]
        rows = []
        for m in ("xgboost", "random_forest", "rain_threshold"):
            for scheme, df, reg in [("Random split", gm.query("scheme == 'random_split'"), "all"),
                                    ("Unseen years", pooled, "all"),
                                    ("Dec 2014 flood", bt.query("scheme == 'backtest_2014_kelantan'"), "east_coast"),
                                    ("Dec 2021 flood", bt.query("scheme == 'backtest_2021_klang'"), "west_coast")]:
                r = df[(df.model == m) & (df.region == reg)]
                rows.append(dict(Model=MODEL_NAMES[m], Test=scheme, F1=r.f1.iloc[0]))
        comp = pd.DataFrame(rows)
        fig = go.Figure()
        for m, c in [("Rainfall rule", "#D0D5DD"), ("Random Forest", "#14B8A6"), ("XGBoost", ACCENT)]:
            s = comp[comp.Model == m]
            fig.add_scatter(x=s.F1, y=s.Test, mode="markers+text" if m == "XGBoost" else "markers", name=m,
                            text=s.F1.map(lambda v: f"{v:.2f}"), textposition="top center",
                            marker=dict(size=16 if m == "XGBoost" else 12, color=c, line=dict(color="white", width=1.5)))
        fig.update_layout(title="A random split makes the model look twice as good", height=380,
                          xaxis=dict(range=[0, 1], title="F1 score", showgrid=True, gridcolor="#F2F4F7"),
                          yaxis=dict(categoryorder="array", categoryarray=["Dec 2021 flood", "Dec 2014 flood",
                                                                           "Unseen years", "Random split"]),
                          legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
        chart(fig)
        cc = gm[gm.scheme.str.startswith("train_")]
        e2w = cc[cc.scheme == "train_east_coast_test_west_coast"].f1.iloc[0]
        w2e = cc[cc.scheme == "train_west_coast_test_east_coast"].f1.iloc[0]
        kpis([("Trained east, tested west", f"{e2w:.2f}", "F1: the model does not transfer"),
              ("Trained west, tested east", f"{w2e:.2f}", "F1: the model does not transfer")])

    with t3:
        imp = T["feature_importance"].copy()
        imp["Feature"] = imp.feature.map(lambda f: FEATURE_LABEL.get(f, f))
        imp["Group"] = imp.group.map(GROUP_LABEL)
        a, b = st.columns([3, 2], gap="medium")
        with a, card("imp"):
            top = imp.sort_values("permutation_pr_auc_drop", ascending=False).head(12)[::-1]
            fig = px.bar(top, x="permutation_pr_auc_drop", y="Feature", color="Group", orientation="h",
                         color_discrete_map=GROUP_COLOR, height=460,
                         labels={"permutation_pr_auc_drop": "Accuracy lost", "Feature": "",
                                 "Group": ""})
            fig.update_layout(title="What drives the predictions", height=520, margin=dict(b=110),
                              legend=dict(orientation="h", y=-0.22, yanchor="top", x=0, font=dict(size=11)))
            chart(fig)
        with b, card("abl"):
            ab = T["ablation_metrics"]
            if ab.empty:
                st.caption("Run train_models.py to add this chart.")
            else:
                e = ab[ab.region == "east_coast"].set_index("variant").pr_auc
                d = (e.drop("All model features") - e["All model features"]).sort_values()
                lab = [v.replace("Without ", "Remove ").replace(" added", "").replace("With ", "Add ")
                       .replace("district rainfall", "local rain").replace("catchment rainfall", "upstream rain")
                       .replace("season & region", "season").replace("river discharge", "river flow")
                       .replace("rain intensity", "rain bursts").replace("exposure & urbanisation",
                                                                        "population & river distance")
                       for v in d.index]
                fig = go.Figure(go.Bar(x=d.values, y=lab, orientation="h",
                                       marker_color=[LEVEL_COLOR["Danger"] if v < -0.005 else "#D0D5DD" for v in d.values],
                                       text=[f"{v:+.3f}" for v in d.values], textposition="inside",
                                       insidetextanchor="start", textfont=dict(color="white", size=11)))
                fig.update_layout(title="Remove a group, see what breaks", height=460,
                                  xaxis=dict(title="Change in PR-AUC (east coast)", zeroline=True,
                                             zerolinecolor=FAINT), yaxis=dict(showgrid=False))
                chart(fig)
                st.markdown('<div class="small">Red = the model gets clearly worse without it. Population density '
                            'and distance to river were tested and left out: they did not help.</div>',
                            unsafe_allow_html=True)

    with t4:
        with card("cm"):
            section("Confusion matrices", "East coast, all scored days")
            cols = st.columns(4)
            for col, m in zip(cols, MODEL_NAMES):
                r = pooled[(pooled.model == m) & (pooled.region == "east_coast")].iloc[0]
                fig = px.imshow([[r.tn, r.fp], [r.fn, r.tp]], text_auto=True, x=["No flood", "Flood"],
                                y=["No flood", "Flood"], color_continuous_scale=["#FFFFFF", ACCENT], height=250,
                                labels=dict(x="Predicted", y="Actual"))
                fig.update_layout(title=MODEL_NAMES[m], coloraxis_showscale=False, margin=dict(t=36, b=0, l=0, r=0))
                with col:
                    chart(fig)
        st.write("")
        with card("full"):
            section("All metrics", "Year-block cross-validation, pooled over 2010–2024")
            st.dataframe(pooled.assign(Region=pooled.region.map(REGION_NAMES))[
                ["Model", "Region", "precision", "recall", "f1", "pr_auc", "roc_auc", "events_detected", "events"]]
                .rename(columns={"precision": "Precision", "recall": "Recall", "f1": "F1", "pr_auc": "PR-AUC",
                                 "roc_auc": "ROC-AUC", "events_detected": "Events caught", "events": "Events"}).round(3),
                hide_index=True, width="stretch")
        fc, fs = T["feature_set_comparison"], T["feature_set_significance"]
        if not fc.empty:
            st.write("")
            with card("sat"):
                section("With and without satellite rainfall",
                        "Same labels, folds, settings and thresholds; only the rainfall inputs differ")
                show = fc.assign(Model=fc.model.map(MODEL_NAMES)).rename(columns={
                    "inputs": "Inputs", "test": "Test", "f1": "F1", "precision": "Precision", "recall": "Recall / share",
                    "pr_auc": "PR-AUC", "events_caught": "Caught"})
                st.dataframe(show[["Model", "Inputs", "Test", "F1", "Precision", "Recall / share", "PR-AUC", "Caught"]]
                             .round(3), hide_index=True, width="stretch")
                for _, r in fs[fs.region == "east_coast"].iterrows():
                    st.markdown(f'<div class="small">{MODEL_NAMES[r.model]}, east coast: satellite rainfall adds '
                                f'{r.f1_gain:+.2f} F1 (95% range {r.f1_gain_lo:+.2f} to {r.f1_gain_hi:+.2f}, '
                                f'p {fmt_p(r.p_f1_not_better)}) and {r.pr_auc_gain:+.2f} PR-AUC '
                                f'(p {fmt_p(r.p_pr_auc_not_better)}).</div>', unsafe_allow_html=True)


def page_data_quality():
    ev = T["flood_events"]
    added = ev.notes.fillna("").str.contains("Nov 2026 label review")
    kpis([("Verified flood days", f"{int(PRED.flood.sum()):,}", "each traceable to a cited report"),
          ("Flood events", ev.event_id.nunique(), f"{int(added.sum())} district-events added in the label review"),
          ("West-coast flood days", int(PRED[(PRED.region == 'west_coast')].flood.sum()), "the scarcest part of the data"),
          ("Rainfall sources", 1 + 2 * int(not T["rain_comparison"].empty),
           "ERA5, NASA IMERG and CHIRPS compared" if not T["rain_comparison"].empty else "ERA5 reanalysis")])
    st.write("")
    rc = T["rain_comparison"]
    if not rc.empty:
        with card("raincmp"):
            section("How much rain did each source see in the big storms?",
                    "District-average totals, compared with rain-gauge reports for the same storm")
            fig = px.bar(rc, x="storm", y="mm", color="source", barmode="group", text_auto=".0f", height=380,
                         color_discrete_map={"ERA5 (model inputs)": "#98A2B3", "CHIRPS (satellite + gauges)": "#14B8A6",
                                             "IMERG (satellite)": ACCENT, "Rain gauge (reported)": ACCENT_2},
                         labels={"mm": "Rain (mm)", "storm": "", "source": ""})
            fig.update_layout(legend=dict(orientation="h", y=1.12))
            chart(fig)
            st.markdown('<div class="small">Gauge values are single stations at the storm centre; district averages are '
                        'naturally lower, but ERA5 misses far more of the storm than the satellite products.</div>',
                        unsafe_allow_html=True)
        st.write("")
    with card("checks"):
        a, b = st.columns([2, 3], gap="medium")
        with a:
            section("What is checked automatically")
            st.markdown("""
- Every district has every day, 2010–2024; no duplicates
- Rain, temperature, humidity, river flow and terrain within physical ranges
- Rolling rain totals, lags and flood history built only from past days
- Every flood day traces back to a dated, cited report
- Unverified days never used as "no flood" in training
- Backtest windows held out; folds are year blocks
- Every training-year prediction is out-of-fold
""")
        with b:
            section("Flood label review (Nov 2026)", "Suspected flood periods checked against news and official reports")
            lr = T["label_review"]
            if lr.empty:
                st.caption("No review log found.")
            else:
                st.dataframe(lr[["candidate_or_gap", "dates", "outcome", "detail"]].rename(columns={
                    "candidate_or_gap": "Period checked", "dates": "Dates", "outcome": "Outcome", "detail": "Detail"}),
                    hide_index=True, width="stretch", height=360)


def page_data():
    title("Data explorer", "93,143 district-days, 2010–2024")
    t1, t2, t3, t4, t5 = st.tabs(["Rain and rivers", "When floods happen", "Flood days vs normal days", "Districts",
                                  "Data quality"])
    d = PRED.assign(Region=PRED.region.map(REGION_NAMES))
    with t5:
        page_data_quality()
    with t1, card("ts"):
        c1, c2 = st.columns([1, 2])
        names = sorted(d.district.unique())
        dn = c1.selectbox("District", names, index=names.index("Kuala Krai"))
        rng = c2.slider("Period", min_value=d.date.min().to_pydatetime(), max_value=d.date.max().to_pydatetime(),
                        value=(pd.Timestamp("2014-10-01").to_pydatetime(), pd.Timestamp("2015-02-28").to_pydatetime()),
                        format="MMM YYYY")
        s = d[(d.district == dn) & d.date.between(*rng)]
        fig = rain_river(s, height=360)
        for dt in s.date[s.flood == 1]:
            fig.add_vrect(x0=dt - pd.Timedelta(hours=12), x1=dt + pd.Timedelta(hours=12),
                          fillcolor=LEVEL_COLOR["Danger"], opacity=0.12, line_width=0)
        fig.update_layout(title="Rain and river flow (red = flood day)")
        chart(fig)
        st.download_button("Download CSV", s.drop(columns=["Region"]).to_csv(index=False), file_name=f"{dn}.csv")

    with t2:
        a, b = st.columns([3, 2], gap="medium")
        with a, card("cal"):
            y = d.assign(year=d.date.dt.year).groupby(["district", "year"]).flood.sum().unstack(fill_value=0)
            y = y.loc[d.drop_duplicates("district").sort_values(["region", "district"]).district]
            fig = go.Figure(go.Heatmap(z=y.values, x=y.columns, y=y.index, colorscale=["#FFFFFF", "#FECDCA", "#E5484D", "#7A271A"],
                                       xgap=2, ygap=2, colorbar=dict(title="Flood<br>days", thickness=10),
                                       hovertemplate="%{y}, %{x}: %{z} flood days<extra></extra>"))
            fig.update_layout(title="Flood days per district and year", height=480, yaxis=dict(showgrid=False),
                              xaxis=dict(dtick=1))
            chart(fig)
            st.markdown('<div class="small">2014 stands out. Gaps before 2017 partly reflect less online news coverage.</div>',
                        unsafe_allow_html=True)
        with b, card("season"):
            m = d.assign(month=d.date.dt.strftime("%b"), mn=d.date.dt.month).groupby(["mn", "month", "Region"]) \
                .flood.sum().reset_index()
            fig = px.bar(m, x="month", y="flood", color="Region", color_discrete_map=REGION_COLOR, barmode="group",
                         height=480, labels={"flood": "Flood days", "month": ""})
            fig.update_layout(title="The monsoon peak: November to January", legend=dict(orientation="h", y=-0.12))
            chart(fig)

    with t3, card("box"):
        var = st.segmented_control("Measure", ["7-day rain", "River flow vs normal", "Soil wetness", "Heaviest 3 hours"],
                                   default="7-day rain") or "7-day rain"
        col = {"7-day rain": "rain_7d_mm", "River flow vs normal": "discharge_ratio_to_median",
               "Soil wetness": "api_k090", "Heaviest 3 hours": "rain_max_3h_mm"}[var]
        s = d[d.split == "train_pool"].assign(Day=lambda x: np.where(x.flood_next_day == 1, "Day before a flood", "Normal day"))
        med = s.groupby(["Region", "Day"])[col].median().unstack()
        fig = px.box(s, x="Region", y=col, color="Day", points=False, height=420,
                     color_discrete_map={"Day before a flood": LEVEL_COLOR["Danger"], "Normal day": "#D0D5DD"},
                     labels={col: var, "Region": ""})
        ratio = med["Day before a flood"]["East coast"] / max(med["Normal day"]["East coast"], 1e-9)
        fig.update_layout(title=f"East coast: the day before a flood has {ratio:.1f}× the usual {var.lower()}",
                          legend=dict(orientation="h", y=1.1, x=1, xanchor="right"))
        chart(fig)

    with t4, card("prof"):
        us = T["unit_static"].copy()
        us = us.join(d.groupby("unit_id").agg(flood_days=("flood", "sum"), rain=("rain_mm", "mean")), on="unit_id")
        st.dataframe(us.assign(Region=us.region.map(REGION_NAMES), rain=(us.rain * 365).round(0))[
            ["district", "Region", "flood_days", "rain", "pop_density_km2", "catchment_area_km2",
             "catchment_mean_elev_m", "local_pct_flat"]]
            .rename(columns={"district": "District", "flood_days": "Flood days", "rain": "Rain per year (mm)",
                             "pop_density_km2": "People per km²", "catchment_area_km2": "Catchment (km²)",
                             "catchment_mean_elev_m": "Catchment height (m)", "local_pct_flat": "Flat floodplain (%)"})
            .round(0), hide_index=True, width="stretch", height=640)


def page_about():
    title("About")
    a, b = st.columns([3, 2], gap="medium")
    with a, card("what"):
        section("What this is")
        st.markdown("""
A machine-learning model that estimates, each day, the chance that a district floods the next day. It covers
10 east-coast districts (monsoon floods) and 7 west-coast districts (flash floods), trained on 2010–2024.

**Risk index.** 0–100, where 50 is the point at which the model raises an alarm.
Normal under 25, Alert 25–50, Warning 50–75, Danger 75 and above.

**How it was tested.** Each block of years was predicted by a model that never saw it. The December 2014 and
December 2021 floods were held out completely and replayed afterwards. Differences between models are tested
with bootstrap confidence ranges, and the data pipeline is checked by automated tests.

**Past dates.** The risk shown for any date from 2010 to 2024 comes from a model that was not trained on that
period, so it shows what the model would have predicted without knowing the outcome.
""")
    with b, card("limits"):
        section("Good to know")
        st.markdown("""
- Rainfall comes from reanalysis (ERA5) and satellites (NASA IMERG, CHIRPS). All underestimate the most extreme
  storms compared with rain gauges, ERA5 the most.
- River flow is modelled, not read from JPS gauges.
- Flood records come from news and official reports, which are thinner before 2017.
- West-coast flash floods are hard to predict from daily data.
- The live view uses weather forecasts, which can differ from the training data.
""")
        st.markdown(f'<div class="banner" style="margin-top:8px">Research prototype. Not an official flood warning. '
                    f'For official information use JPS Public Infobanjir, MetMalaysia and NADMA.</div>',
                    unsafe_allow_html=True)
    st.write("")
    with card("sources"):
        section("Data sources")
        st.dataframe(pd.DataFrame([
            ("Rain, wind", "ERA5 reanalysis, ECMWF"), ("Satellite rain", "NASA GPM IMERG and CHIRPS, via SERVIR ClimateSERV"), ("Temperature, humidity", "ERA5-Land, ECMWF"),
            ("River flow", "GloFAS, Copernicus"), ("Terrain", "Copernicus DEM, 90 m"),
            ("River catchments", "HydroBASINS"), ("District boundaries", "geoBoundaries"),
            ("Population", "DOSM (OpenDOSM)"), ("River alert levels", "JPS Public Infobanjir"),
            ("Flood records", "Bernama, The Star, Malay Mail, Sinar Harian and others, with NADMA and JPS figures"),
            ("Live forecast", "Open-Meteo"),
        ], columns=["Data", "Source"]), hide_index=True, width="stretch")


@st.dialog("Flood assistant", width="large")
def chat_dialog():
    f, _ = live_outlook()
    official_info = {"warnings": met_warnings(), "forecasts": met_forecasts_all(), "rivers": river_now(),
                     "news": flood_news(wait=False)}           # never make the assistant wait for the news
    chat.render(PRED, T, CFG, f, FEATURE_LABEL, official_info, hist=HIST)


with st.container(key="askbar"):
    if st.button("Ask the assistant", key="ask-open"):
        chat_dialog()

def page_news():
    title("Flood news", "Floods, flash floods and heavy rain in Kelantan, Terengganu, Selangor and Kuala Lumpur")
    with st.spinner("Collecting the latest stories (first visit after a restart takes about 30 seconds)…"):
        feed = flood_news()
    if feed is None or not len(feed):
        st.markdown('<div class="banner">News feeds are not answering right now. Please try again shortly.</div>',
                    unsafe_allow_html=True)
        return
    c1, c2, _ = st.columns([3, 2, 2], vertical_alignment="bottom")
    kind_ = c1.segmented_control("Type", ["All", "Flash flood", "Flood", "Heavy rain"], default="All",
                                 label_visibility="collapsed", key="hero-news-kind") or "All"
    area = c2.selectbox("Area", ["All areas", "Kelantan", "Terengganu", "Selangor", "Kuala Lumpur"],
                        label_visibility="collapsed", key="news-area")
    f = feed.copy()
    state_of = PRED.drop_duplicates("unit_id").set_index("unit_id").state.replace({"WP Kuala Lumpur": "Kuala Lumpur"})
    f["area"] = f.unit_id.map(state_of).fillna(f.state)
    if kind_ != "All":
        f = f[f.kind == kind_]
    if area != "All areas":
        f = f[f.area == area]
    st.write("")
    main, side = st.columns([8, 3], gap="large")
    with main, card("newsmain"):
        if not len(f):
            st.markdown("No stories match these filters in the last 2 days.")
        else:
            has_img = f.image.apply(lambda v: isinstance(v, str) and v.startswith("http"))
            pics, plain = f[has_img], f[~has_img]
            if len(pics):
                st.html(_story(pics.iloc[0], lead=True) + "".join(_story(r) for _, r in pics.iloc[1:25].iterrows()))
                if len(pics) > 25:
                    with st.expander(f"{len(pics) - 25} older stories"):
                        st.html("".join(_story(r) for _, r in pics.iloc[25:].iterrows()))
            if len(plain):
                st.html('<div class="nf-more"><h4>More headlines</h4>' +
                        "".join(_headline(r) for _, r in plain.iterrows()) + "</div>")
    with side, card("newsside"):
        counts = feed.kind.value_counts()
        places = pd.Series([p for u in feed.unit_ids.dropna() for p in str(u).split(";") if p]).value_counts()
        names = PRED.drop_duplicates("unit_id").set_index("unit_id").district
        stats = "".join(f'<div class="nf-stat"><span><span class="tag tag-{NEWS_TAG[k]}">{k}</span></span>'
                        f'<b>{int(counts.get(k, 0))}</b></div>' for k in NEWS_TAG)
        chips = "".join(f'<span class="nf-chip">{names.get(u, u)} · {n}</span>' for u, n in places.head(10).items())
        st.markdown(f'<div class="nf-side"><h4>Last 2 days</h4>{stats}<div style="height:18px"></div>'
                    f'<h4>Districts in the news</h4>{chips or "<span class=small>None named</span>"}'
                    f'<div style="height:18px"></div><h4>Official sources</h4>'
                    '<div class="small" style="font-size:.84rem;line-height:1.7">'
                    '<a href="https://publicinfobanjir.water.gov.my" target="_blank">JPS Public Infobanjir</a> · river levels<br>'
                    '<a href="https://www.met.gov.my" target="_blank">MetMalaysia</a> · weather warnings<br>'
                    '<a href="https://portalbencana.nadma.gov.my" target="_blank">NADMA Portal Bencana</a> · disasters'
                    '</div></div>', unsafe_allow_html=True)
    at = news.get_feed(wait=False)[1]
    st.markdown('<div class="small" style="margin-top:14px">Stories from Malaysian news outlets (their own feeds, '
                'Bing News and Google News), last 2 days, refreshed every 20 minutes'
                f'{f" (last update {at:%d %b, %H:%M})" if at is not None else ""}. Photos and summaries belong to the '
                'outlets. Not verified by this project; follow official sources for safety.</div>',
                unsafe_allow_html=True)


nav = st.navigation([st.Page(page_dashboard, title="Dashboard", default=True, url_path="dashboard"),
                     st.Page(page_news, title="News", url_path="news"),
                     st.Page(page_events, title="Flood events", url_path="events"),
                     st.Page(page_results, title="Model results", url_path="results"),
                     st.Page(page_data, title="Data explorer", url_path="data"),
                     st.Page(page_about, title="About", url_path="about")],
                    position="top")
nav.run()
