"""
Early-warning variant: predict a flood in any of the next 3 days (flood_within_3d) instead of tomorrow only.

    python early_warning.py

The next-day model raised its alarms only once floods had begun. This script trains the same XGBoost on the
3-day target with the same protocol (year-block CV, threshold per coast chosen on the training years only, the
2014 and 2021 windows held out), then measures how often each model warns BEFORE the first flood day of an event.

Outputs: results/early_warning.csv (onset detection and lead time), results/early_warning_events.csv,
app_data/early_warning_predictions.csv.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from train_models import DATA, FEATURES, make_model, region_thr, thr_rows

HERE = Path(__file__).resolve().parent
RESULTS, APP = HERE / "results", HERE / "app_data"
TARGET = "flood_within_3d"
LEAD = 3


def load():
    d = pd.read_csv(DATA, parse_dates=["date"], low_memory=False, dtype={"ref_station_id": str, "candidate_id": str})
    d = d.sort_values(["unit_id", "date"]).reset_index(drop=True)
    d["is_east"] = (d.region == "east_coast").astype(int)
    d[FEATURES] = d[FEATURES].fillna(0)
    g = d.groupby("unit_id").label_status
    unsure = pd.concat([g.shift(-k).isin(["unverified_candidate", "flood_extended"]) for k in (1, 2, 3)], axis=1).any(axis=1)
    d["use_3d"] = (d[TARGET].notna() & ~unsure).astype(int)        # all three target days must be trustworthy
    return d


def onsets(d):
    """First reported flood day of every district-event."""
    f = d[d.flood == 1]
    return f.groupby("event_uid").agg(unit_id=("unit_id", "first"), district=("district", "first"),
                                      region=("region", "first"), onset=("date", "min"), split=("split", "first"))


def warned_before(alarms, ev):
    """For each event: was there an alarm in the LEAD days before onset, and how many days ahead was the first one."""
    a = alarms[alarms.alarm == 1].groupby("unit_id").date.apply(set)
    out = []
    for e, r in ev.iterrows():
        days = a.get(r.unit_id, set())
        ahead = [k for k in range(1, LEAD + 1) if r.onset - pd.Timedelta(days=k) in days]
        out.append(dict(event=e, warned=bool(ahead), lead_days=max(ahead) if ahead else 0))
    return pd.DataFrame(out).set_index("event")


def scores(d, target, use_col, params):
    """Year-block CV that scores EVERY day of each held-out block (also the uncertain days just before reported
    onsets, which are not used for training), plus the final model on the two backtest windows."""
    pool = d[d.split == "train_pool"].reset_index(drop=True)
    fit_rows = pool[use_col].values == 1
    X, y, w = pool[FEATURES], pool[target].fillna(0).astype(int).values, pool.sample_weight.values
    f, rg = pool.cv_fold.values, pool.region.values
    p, alarm, thrs = np.zeros(len(pool)), np.zeros(len(pool), int), []
    for k in sorted(np.unique(f)):
        trn = (f != k) & fit_rows
        s_in, inner = np.zeros(trn.sum()), f[trn]
        for j in np.unique(inner):                                   # inner CV only for the alarm threshold
            a, b = inner != j, inner == j
            s_in[b] = make_model("xgboost", params).fit(X[trn][a], y[trn][a], sample_weight=w[trn][a]) \
                .predict_proba(X[trn][b])[:, 1]
        thr = region_thr(y[trn], s_in, rg[trn])
        te = f == k
        p[te] = make_model("xgboost", params).fit(X[trn], y[trn], sample_weight=w[trn]).predict_proba(X[te])[:, 1]
        alarm[te] = p[te] >= thr_rows(thr, rg[te])
        thrs.append(thr)
    final_thr = {r: float(np.median([t[r] for t in thrs])) for r in ("east_coast", "west_coast")}
    final = make_model("xgboost", params).fit(X[fit_rows], y[fit_rows], sample_weight=w[fit_rows])
    bt = d[d.split.str.startswith("backtest")].copy()
    bt["p"] = final.predict_proba(bt[FEATURES])[:, 1]
    bt["alarm"] = (bt.p >= thr_rows(final_thr, bt.region.values)).astype(int)
    out = pd.concat([pool.assign(p=p, alarm=alarm), bt])[["date", "unit_id", "region", "split", "p", "alarm"]]
    return out, final, final_thr


def main():
    d = load()
    params = json.loads((HERE / "models" / "model_config.json").read_text())["params"]["xgboost"]
    print("Scoring the next-day model on every day of each held-out year block...")
    nd, _, _ = scores(d, "flood_next_day", "use_for_training", params)
    print("Scoring the 3-day early-warning model...")
    scored, final, final_thr = scores(d, TARGET, "use_3d", params)

    ev = onsets(d)
    rows, per_event = [], []
    for name, alarms in [("Next-day model", nd), ("3-day early-warning model", scored)]:
        wb = warned_before(alarms, ev)
        e = ev.join(wb)
        # false alarms: alarm days with no flood in the next LEAD days, per district-year
        s = alarms[["date", "unit_id", "alarm"]].merge(d[["date", "unit_id", TARGET, "split", "region", "use_3d"]],
                                                       on=["date", "unit_id"])
        s = s[(s.use_3d == 1) | s.split.str.startswith("backtest")]
        for scope, m in [("Training years (out-of-fold)", e.split == "train_pool"),
                         ("Dec 2014 backtest", e.split == "backtest_2014_kelantan"),
                         ("Dec 2021 backtest", e.split == "backtest_2021_klang")]:
            for reg in ("east_coast", "west_coast"):
                x = e[m & (e.region == reg)]
                if not len(x):
                    continue
                sp = {"Training years (out-of-fold)": "train_pool", "Dec 2014 backtest": "backtest_2014_kelantan",
                      "Dec 2021 backtest": "backtest_2021_klang"}[scope]
                ss = s[(s.split == sp) & (s.region == reg)]
                fa = ((ss.alarm == 1) & (ss[TARGET] == 0)).sum()
                yrs = ss.date.dt.year.nunique() if sp == "train_pool" else 1
                rows.append(dict(model=name, scope=scope, region=reg, events=len(x), warned_before_onset=int(x.warned.sum()),
                                 share_warned=x.warned.mean(), mean_lead_days=x.loc[x.warned, "lead_days"].mean(),
                                 false_alarm_days=int(fa),
                                 false_alarms_per_district_year=fa / (ss.unit_id.nunique() * yrs) if len(ss) else np.nan))
        per_event.append(e.assign(model=name))
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "early_warning.csv", index=False)
    pd.concat(per_event).reset_index().to_csv(RESULTS / "early_warning_events.csv", index=False)
    scored.rename(columns={"p": "p3"}).to_csv(APP / "early_warning_predictions.csv", index=False, float_format="%.4f")
    for fn in ("early_warning.csv", "early_warning_events.csv"):
        shutil.copy(RESULTS / fn, APP / fn)
    cfg = json.loads((HERE / "models" / "model_config.json").read_text())
    cfg["early_warning_thresholds"] = final_thr
    (HERE / "models" / "model_config.json").write_text(json.dumps(cfg, indent=2))
    shutil.copy(HERE / "models" / "model_config.json", APP / "model_config.json")
    final.save_model(HERE / "models" / "xgboost_early_warning.json")

    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
