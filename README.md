# Predictive Flood Risk Analysis with Machine Learning in Malaysia

Final-year project: next-day flood prediction for 17 districts in the Kelantan, Terengganu, Klang and Langat basins (2010–2024). It uses Random Forest and XGBoost, compared with simple baselines and backtested on the Dec 2014 Kelantan and Dec 2021 Klang Valley floods.

## Run it

```bash
pip install -r requirements.txt
python train_models.py           # ~11 min: trains, evaluates, writes models/, results/, app_data/
python evaluate_extra.py         # ~30 s: confidence ranges, significance tests, calibration
python early_warning.py          # ~1 min: early-warning comparison
python compare_feature_sets.py   # ~10 min: model with vs without satellite rainfall
python -m pytest tests           # data and pipeline checks
python -m streamlit run app.py   # dashboard at http://localhost:8501
```

Run these from inside `flood_risk_project`. Use `python -m streamlit`, not plain `streamlit`: pip installs the `streamlit` command into a user folder that isn't on the Windows PATH.

The dataset is read from `../flood_dataset_workspace/malaysia_flood_dataset_2010_2024_v2.csv`.

## Files

| Path | What it is |
|---|---|
| `train_models.py` | Main pipeline: nested year-block CV, baselines, backtests, random-split and cross-coast tests, feature importance, ablation |
| `evaluate_extra.py` | Bootstrap 95% ranges and significance tests (H2), calibration, rainfall comparison |
| `early_warning.py` | Next-day vs 3-day model: how often each warns before the first flood day |
| `compare_feature_sets.py` | Same model with and without satellite rainfall, with a paired bootstrap of the difference |
| `tests/test_data.py` | 40 automated checks: completeness, ranges, no look-ahead, labels, splits, out-of-fold scoring |
| `app.py`, `chat.py`, `live.py`, `official.py` | Dashboard, Gemini flood assistant, live outlook, MetMalaysia warnings and district forecasts (data.gov.my) |
| `models/` | Final XGBoost (`.json`), Random Forest (`.joblib`), early-warning XGBoost, features, settings and thresholds |
| `results/` | Metric tables for the thesis (CSV) |
| `app_data/` | Dashboard data. `predictions.csv` has one row per district-day with each model's probability and alarm. **These CSVs load straight into Power BI** |

## Method in one paragraph

- **Target:** `flood_next_day`, a verified flood report tomorrow, predicted from data known today.
- **Inputs:** ERA5 and satellite (NASA IMERG, CHIRPS) rainfall, catchment rainfall, river flow, weather, terrain, season and recent flood history. Satellite rain for day *t* ends at 08:00 local time on day *t*, so there is no look-ahead.
- **Validation:** leave-one-year-block-out cross-validation (2010–17, 2018–21, 2022, 2023, 2024). Hyperparameters (by PR-AUC) and alarm thresholds (max F1, one per coast) are chosen by an inner CV on the training years only.
- **Backtests:** the Dec 2014 and Dec 2021 windows are never used for training.
- **Baselines:** a 7-day rainfall percentile threshold and a district-by-month flood climatology.
- **Class imbalance:** class weights plus label-confidence sample weights, with no oversampling.
- **Significance:** cluster bootstrap over district-years (2,000 resamples), plus McNemar's test.

## Results (flood class, November 2026 model)

**RQ2: ML vs baselines (year-block CV, east coast; 95% bootstrap ranges)**

| Model | F1 | PR-AUC |
|---|---|---|
| XGBoost | 0.54 (0.45–0.61) | **0.63** (0.52–0.72) |
| Random Forest | 0.54 | 0.50 |
| Rainfall rule | 0.48 (0.40–0.54) | 0.52 |
| Seasonal average | 0.14 | 0.04 |

- XGBoost ranks flood days **significantly better** than the rainfall rule (PR-AUC p = 0.006; McNemar p = 0.03).
- At the chosen alarm threshold, its F1 gain (+0.06) is borderline (p = 0.07).
- On the west coast all methods score under 0.04 F1, with no significant differences. There are only 51 training flood days, and daily data misses short cloudbursts.

**RQ3: Evaluation scheme matters**

| XGBoost evaluated by | F1 |
|---|---|
| Random 80/20 split | 0.90 |
| Year-block CV (all districts) | 0.30 |
| Backtest Dec 2014, east coast | 0.79 (precision 0.93, recall 0.68; 9 of 10 districts) |
| Backtest Dec 2021, west coast | 0.34 (4 of 7 districts; Random Forest 0.58, 7 of 7) |
| Train east → test west | 0.00 |

- A random split hugely overstates skill.
- West-coast backtest scores swing between feature sets (0.34–0.69), so treat them as uncertain.
- Random split 0.90 vs unseen years 0.30: the gap is the clearest evidence for H3.
- About **40% of east-coast floods** get an alarm about 2 days before the first reported flood day. Training on "flood within 3 days" did not improve this.

**RQ1: Key features.** The most important feature is **satellite soil wetness** (IMERG antecedent rainfall), followed by 30-day rain, 3-day satellite rain, wind, upstream catchment rain and peak river flow. In the ablation:
- Adding satellite rainfall raised east-coast PR-AUC from 0.54 to 0.62.
- In a like-for-like comparison (`compare_feature_sets.py`), satellite rainfall adds +0.08 F1 for XGBoost (95% range +0.04 to +0.12, p < 0.001) and +0.16 for Random Forest on the east coast. It also lifts the Dec 2014 backtest from 0.69 to 0.79 and doubles the floods warned before onset (21% to 38%). West-coast skill is unchanged.
- Population density and distance to river did not help.

**Reliability.** The raw probabilities are overconfident, so the maps show an isotonic-calibrated "chance of flood". On the east coast this lifts the Brier skill score above zero.

## Dashboard pages

| Page | What it shows |
|---|---|
| Dashboard | Live next-day risk (or any past date): district map, ranked district list, key numbers, active MetMalaysia warnings, JPS river stations at Alert or above, the official 7-day forecast and 60-day rain, river flow and risk for one district |
| News | Live feed of flood, flash-flood and heavy-rain stories for the study area: photos and summaries from outlet RSS feeds (Malay Mail, FMT, Berita Harian, NST, The Sun, Utusan, Harian Metro, Kosmo, Sinar Harian, Bernama) plus Google News, with type and area filters; refreshed every 30 min (`news.py`) |
| Flood events | Dec 2014 and Dec 2021 replays: animated map, district-by-day risk timeline, results per district |
| Model results | Accuracy against baselines (RQ2), fair testing and cross-coast transfer (RQ3), flood drivers and ablation (RQ1), full tables |
| Data explorer | Rain and river series, flood calendar, monsoon seasonality, flood days vs normal days, district profiles |
| About | What it is, risk index, data sources, limitations, disclaimer |

**Risk index (0–100).** 50 is the alarm threshold for that coast, so the east and west coasts read on one scale. Levels follow the JPS names: Normal (under 25), Alert (25–50), Warning (50–75) and Danger (75 and above). These are model levels, not river levels.

## Flood assistant (Gemini chat)

The **Ask the assistant** button (top right; bottom right on phones) opens a chat that answers questions about floods in
the 17 districts. It uses only this project's data: every question is sent with a summary of the dataset, the
model results and the live outlook, and Gemini can look up exact rows (`district_daily`, `risk_on_date`,
`flood_records` in `chat.py`). It declines unrelated questions, and nothing is taken from the public web.

**Turn it on**
1. Create a free API key at Google AI Studio (aistudio.google.com).
2. On Streamlit Community Cloud, open the app, then **Settings → Secrets**, and paste:
   ```toml
   GEMINI_API_KEY = "your-key"
   ```
   The app restarts by itself.
3. For local testing, copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and put the key there.
   That file is in `.gitignore`, so it never reaches GitHub.

Any Gemini key works (`AIza…` or the newer `AQ.…` format). The app tries the **Gemini API** first and **Vertex AI**
second. Whichever service the key's Google Cloud project has enabled will answer. `GEMINI_USE_VERTEX = true` or `false`
in secrets forces one of them.

Models: the app tries `GEMINI_MODEL` (if set), then `gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, `gemini-3.6-flash`
and `gemini-3.5-flash`. Answers stream word by word.
- A model that is busy (503), over the free per-minute quota (429) or slow (25 s) is skipped for the next one.
- A retired model is replaced by the one Google suggests, or by the newest Flash model the key can use.
- On 19 Nov 2026, gemini-3.1-flash-lite answered in 1-3 s (2.1 s on the live site), gemini-3.5-flash-lite in 6-18 s, and the full Flash models timed out or were overloaded. Re-check with `python scripts/time_models.py`.
- Earlier tests: full Flash models took 17 s or timed out and hit
  the free quota after a few questions.

**Limits:** 30 questions per visitor session, short answers, and the last 10 messages are kept as context.

## Recent floods, 2025–2026

`app_data/recent_flood_reports.csv` lists 28 district flood reports (15 events, Apr 2025 to Nov 2026) for the study
districts. Each row has its report dates, a news or official source and a link. It is shown on the Flood events page,
and the assistant uses it for questions about 2025–26, including the `recent_flood_reports` lookup tool. These records
are **not** used for training, so the model and its published results are unchanged. "No report" means none is in
the list, not that no flood happened.

## Daily updates (2025 onwards)

`daily_update.py` runs twice a day (08:30 and 20:30 Malaysia time) through a GitHub Action
(`.github/workflows/daily-update.yml`). Each run commits the changed files in `app_data/`, and Streamlit Cloud
redeploys by itself. You can also start it by hand from the repository's **Actions** tab, or locally with
`python daily_update.py`.

| Step | What it does | Output |
|---|---|---|
| weather | Rain, wind, temperature and humidity (ERA5, the training source) and GloFAS river flow for every district-day from 1 Jan 2025 to yesterday, scored by the final model. ERA5 arrives about 5 days late, so the last few days use the forecast model's analysis until ERA5 replaces them. | `daily_since_2025.csv`, `daily_raw_since_2025.csv` |
| jps | Official river water levels from JPS Public Infobanjir for the ~135 stations in the study districts, with each district's worst level (Normal, Alert, Warning, Danger) | `jps_river_status.csv` |
| news | Google News headlines that name a study district and describe a real flood (forecast and preparedness stories are filtered out). Marked unconfirmed. | `flood_news_candidates.csv` |

- The model is **not retrained**. Its tested results stay fixed; 2025+ data is scored and shown, never used for
  training or for the metric tables.
- On Nov–Dec 2024, where both exist, the new rain and river data match the training dataset exactly
  (`tests/test_daily.py`).
- Flood days from 2025 come from the reviewed report list. JPS river levels are shown and logged, but not counted as flood days.
- The live dashboard also reads JPS river levels directly, every 15 minutes, so it never depends on the scheduled job or on any personal computer.
- JKM InfoBencana (relief centres) does not answer cloud servers, so it is not used. `python daily_update.py jkm` still works from a Malaysian connection.
  News headlines are not counted until someone checks them and adds them to `recent_flood_reports.csv`.
- The dashboard's **Past date** picker, the assistant's lookup tools and the Flood events page all use this data.

## Proposal variables tested but not used

Population density (DOSM), district area and distance to river were added to the dataset, as the proposal planned. In the ablation (`results/ablation_metrics.csv`) they did not improve cross-validated skill. With only 17 districts, a fixed per-district value acts like a district ID. The final model therefore leaves them out.

## Deploy (free)

1. Push this folder to a GitHub repository. `predictions.csv` is 22 MB, under GitHub's 100 MB limit.
2. On [share.streamlit.io](https://share.streamlit.io), choose **New app**, pick the repository and set the main file to `app.py`.

## Limitations

- Even satellite rainfall underestimates storm peaks compared with gauges. ClimateSERV's IMERG ends on 1 Jun 2024, so later days use CHIRPS.
- Discharge is modelled river flow, not JPS water level.
- Labels come from news and official reports, which are sparse before 2017. Unconfirmed suspected periods are excluded, not labelled "no flood".
- The west coast has few flood examples (51 training days), so its scores are uncertain.
- The live page uses forecast rain in place of satellite rain, and recent flood history is set to zero.

The dashboard is a research prototype, not an official warning system.
