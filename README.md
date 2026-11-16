# Predictive Flood Risk Analysis with Machine Learning in Malaysia

Final-year project: next-day flood prediction for 17 districts in the Kelantan, Terengganu, Klang and Langat basins (2010–2024). It uses Random Forest and XGBoost, compared with simple baselines and backtested on the Dec 2014 Kelantan and Dec 2021 Klang Valley floods.

## Run it

```bash
pip install -r requirements.txt
python train_models.py      # ~6 min: trains, evaluates, writes models/, results/, app_data/
python -m streamlit run app.py   # dashboard at http://localhost:8501
```

Run these from inside `flood_risk_project`. Use `python -m streamlit`, not plain `streamlit`: pip installs the `streamlit` command into a user folder that isn't on the Windows PATH.

The dataset is read from `../flood_dataset_workspace/malaysia_flood_dataset_2010_2024_v2.csv`.

## Files

| Path | What it is |
|---|---|
| `train_models.py` | The whole modelling pipeline: nested year-block CV, baselines, backtests, random-split and cross-coast tests, feature importance |
| `app.py` | Streamlit dashboard (8 pages, white theme in `.streamlit/config.toml`). Reads `app_data/` |
| `live.py` | Live outlook: builds the same features from Open-Meteo forecasts and GloFAS river forecasts, scores them with the final XGBoost model |
| `models/` | Final XGBoost (`.json`) and Random Forest (`.joblib`), plus features, hyperparameters and alarm thresholds |
| `results/` | Metric tables for the thesis (CSV) |
| `app_data/` | Dashboard data. `predictions.csv` has one row per district-day, with each model's probability and alarm. **These CSVs load straight into Power BI** |

## Method in one paragraph

- **Target:** `flood_next_day`, a verified flood report tomorrow, predicted from data known today.
- **Validation:** leave-one-year-block-out cross-validation (2010–17, 2018–21, 2022, 2023, 2024). Hyperparameters (by PR-AUC) and alarm thresholds (max F1, one per coast) are chosen by an inner CV on the training years only.
- **Backtests:** the two backtest windows are never used for training. Final models are refit on all other years and replayed on them.
- **Baselines:** a 7-day rainfall percentile threshold and a district-by-month flood climatology.
- **Class imbalance:** handled with class weights plus label-confidence sample weights, with no oversampling.

## Results (flood class)

**RQ2: ML vs baselines (year-block CV, F1)**

| Model | East coast | West coast |
|---|---|---|
| XGBoost | **0.55** (P 0.59, R 0.51, PR-AUC 0.58) | 0.02 |
| Random Forest | 0.44 | 0.02 |
| Rain threshold | 0.48 | 0.05 |
| Climatology | 0.14 | 0.01 |

XGBoost beats both baselines on the east coast. On the west coast, no method works well. There are only 32 flood days to learn from, and daily reanalysis rain misses short cloudbursts.

**RQ3: Evaluation scheme matters**

| XGBoost evaluated by | F1 |
|---|---|
| Random 80/20 split | 0.75 |
| Year-block CV | 0.39 |
| Backtest Dec 2014, east coast | 0.73 (precision 0.97, recall 0.59; 9 of 10 district-events detected) |
| Backtest Dec 2021, west coast | 0.37 (recall 0.32; 3 of 5 district-events detected; all baselines 0) |
| Train east → test west | 0.00 |

Three findings support H3:
- A random split doubles the apparent skill, because days from the same flood land in both the training and test sets.
- The two disasters behave differently. In both, the ML models raised alarms only after the first reported flood day, never before it.
- A model trained on one coast does not transfer to the other.

**RQ1: Key features.** Measured by permutation importance on unseen years, the most important features are:
- the northeast-monsoon season flag
- 3-day maximum river discharge
- antecedent precipitation index
- 7-day catchment rainfall
- 7-day district rainfall

This supports H1 for rainfall accumulation. Terrain features add little, because they are fixed per district.

## Dashboard pages

| Page | What it shows |
|---|---|
| Dashboard | Live next-day risk (or any past date): district map, ranked district list, key numbers, 60-day rain, river flow and risk for one district |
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

Models: the app tries `GEMINI_MODEL` (if set), then `gemini-3.6-flash`, `gemini-3.5-flash` and `gemini-3.8-flash`.
A model that is busy or slow (Google's "high demand" 503 / 504 errors, or more than 30 s) is skipped. A retired model
is replaced by the one Google suggests, or by the newest Flash model the key can use. The working model is remembered.
In November 2026 tests, `gemini-3.6-flash` answered in 2-8 s while 3.7 and 3.8 were often overloaded.

**Limits:** 30 questions per visitor session, short answers, and the last 10 messages are kept as context.

## Proposal variables tested but not used

Population density (DOSM), district area and distance to river were added to the dataset, as the proposal planned. In the ablation (`results/ablation_metrics.csv`) they did not improve cross-validated skill. With only 17 districts, a fixed per-district value acts like a district ID. The final model therefore leaves them out.

## Deploy (free)

1. Push this folder to a GitHub repository. `predictions.csv` is 22 MB, under GitHub's 100 MB limit.
2. On [share.streamlit.io](https://share.streamlit.io), choose **New app**, pick the repository and set the main file to `app.py`.

## Limitations

- Rainfall is reanalysis data, which gives 10–30% of gauge-measured extremes.
- Discharge is modelled river flow, not JPS water level.
- Labels come from news reports, which are sparse before 2017.
- The west coast has few flood examples.

The dashboard is a research prototype, not an official warning system.
