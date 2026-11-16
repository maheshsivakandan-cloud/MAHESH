"""
Side-by-side comparison: the model WITHOUT satellite rainfall (ERA5 only) vs WITH it, on the same labels,
the same year-block folds, the same settings and the same threshold procedure.

    python compare_feature_sets.py

For XGBoost and Random Forest, both versions report: cross-validated F1, precision, recall, PR-AUC and flood events
caught per coast; the Dec 2014 and Dec 2021 backtests; how often each warns before the first flood day; and a paired
cluster bootstrap (district-years) of the difference, so it is clear whether the gap is real or noise.

Output: results/feature_set_comparison.csv, results/feature_set_significance.csv (copied to app_data/).
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from train_models import DATA, FEATURE_GROUPS, FEATURES, make_model, region_thr, thr_rows

HERE = Path(__file__).resolve().parent
RESULTS, APP = HERE / "results", HERE / "app_data"
SAT = FEATURE_GROUPS["Satellite rainfall"]
SETS = {"ERA5 only": [f for f in FEATURES if f not in SAT], "ERA5 + satellite": FEATURES}
N_BOOT, SEED = 2000, 7


def score_set(d, feats, kind, params):
    """Nested year-block CV (threshold per coast from inner CV) + final model on the backtest windows."""
    tr = d[(d.split == "train_pool") & (d.use_for_training == 1)].reset_index(drop=True)
    X, y, w, f, rg = tr[feats], tr.flood_next_day.astype(int).values, tr.sample_weight.values, tr.cv_fold.values, tr.region.values
    p, alarm, thrs = np.zeros(len(tr)), np.zeros(len(tr), int), []
    for k in sorted(np.unique(f)):
        trn, te = f != k, f == k
        s_in = np.zeros(trn.sum())
        for j in np.unique(f[trn]):
            a, b = f[trn] != j, f[trn] == j
            s_in[b] = make_model(kind, params).fit(X[trn][a], y[trn][a], sample_weight=w[trn][a]).predict_proba(X[trn][b])[:, 1]
        thr = region_thr(y[trn], s_in, rg[trn])
        p[te] = make_model(kind, params).fit(X[trn], y[trn], sample_weight=w[trn]).predict_proba(X[te])[:, 1]
        alarm[te] = p[te] >= thr_rows(thr, rg[te])
        thrs.append(thr)
    final_thr = {r: float(np.median([t[r] for t in thrs])) for r in ("east_coast", "west_coast")}
    final = make_model(kind, params).fit(X, y, sample_weight=w)
    bt = d[d.split.str.startswith("backtest") & (d.use_for_training == 1)].copy()
    bt["p"] = final.predict_proba(bt[feats])[:, 1]
    bt["alarm"] = (bt.p >= thr_rows(final_thr, bt.region.values)).astype(int)
    return tr.assign(p=p, alarm=alarm), bt


def summarise(name, kind, cv, bt, d):
    rows = []
    for reg in ("east_coast", "west_coast"):
        g = cv[cv.region == reg]
        y, a = g.flood_next_day.astype(int), g.alarm
        ev = g[y == 1].groupby("target_event_uid").alarm.max()
        rows.append(dict(model=kind, inputs=name, test=f"Unseen years, {reg.replace('_', ' ')}",
                         f1=f1_score(y, a), precision=precision_score(y, a, zero_division=0),
                         recall=recall_score(y, a), pr_auc=average_precision_score(y, g.p),
                         events_caught=f"{int(ev.sum())} of {len(ev)}"))
    for split, reg, label in [("backtest_2014_kelantan", "east_coast", "Dec 2014 backtest (east)"),
                              ("backtest_2021_klang", "west_coast", "Dec 2021 backtest (west)")]:
        g = bt[(bt.split == split) & (bt.region == reg)]
        y, a = g.flood_next_day.astype(int), g.alarm
        ev = g[y == 1].groupby("target_event_uid").alarm.max()
        rows.append(dict(model=kind, inputs=name, test=label, f1=f1_score(y, a),
                         precision=precision_score(y, a, zero_division=0), recall=recall_score(y, a),
                         pr_auc=average_precision_score(y, g.p), events_caught=f"{int(ev.sum())} of {len(ev)}"))
    # warned before the first reported flood day (alarm in the 3 days before onset), unseen years, east coast
    alarms = pd.concat([cv, bt])[["date", "unit_id", "alarm"]]
    on = d[(d.flood == 1) & (d.split == "train_pool") & (d.region == "east_coast")].groupby("event_uid") \
        .agg(unit_id=("unit_id", "first"), onset=("date", "min"))
    a = alarms[alarms.alarm == 1].groupby("unit_id").date.apply(set)
    warned = [any(r.onset - pd.Timedelta(days=k) in a.get(r.unit_id, set()) for k in (1, 2, 3)) for _, r in on.iterrows()]
    rows.append(dict(model=kind, inputs=name, test="Warned before onset, east coast",
                     recall=float(np.mean(warned)), events_caught=f"{int(np.sum(warned))} of {len(warned)}"))
    return rows


def paired_bootstrap(kind, cvs):
    """Difference (with satellite minus without) in F1 and PR-AUC, resampling whole district-years."""
    rng = np.random.default_rng(SEED)
    out = []
    a, b = cvs["ERA5 only"], cvs["ERA5 + satellite"]
    for reg in ("east_coast", "west_coast"):
        ga, gb = a[a.region == reg], b[b.region == reg]
        cl = (ga.unit_id + "_" + ga.date.dt.year.astype(str)).values
        uniq = np.unique(cl)
        rows_of = {c: np.flatnonzero(cl == c) for c in uniq}
        y = ga.flood_next_day.astype(int).values
        df1, dap = [], []
        for _ in range(N_BOOT):
            ix = np.concatenate([rows_of[c] for c in rng.choice(uniq, len(uniq))])
            if y[ix].sum() == 0:
                continue
            df1.append(f1_score(y[ix], gb.alarm.values[ix]) - f1_score(y[ix], ga.alarm.values[ix]))
            if len(dap) < 500:
                dap.append(average_precision_score(y[ix], gb.p.values[ix]) - average_precision_score(y[ix], ga.p.values[ix]))
        df1, dap = np.array(df1), np.array(dap)
        out.append(dict(model=kind, region=reg,
                        f1_gain=f1_score(y, gb.alarm) - f1_score(y, ga.alarm),
                        f1_gain_lo=np.percentile(df1, 2.5), f1_gain_hi=np.percentile(df1, 97.5),
                        p_f1_not_better=(np.sum(df1 <= 0) + 1) / (len(df1) + 1),
                        pr_auc_gain=average_precision_score(y, gb.p) - average_precision_score(y, ga.p),
                        pr_auc_gain_lo=np.percentile(dap, 2.5), pr_auc_gain_hi=np.percentile(dap, 97.5),
                        p_pr_auc_not_better=(np.sum(dap <= 0) + 1) / (len(dap) + 1)))
    return out


def main():
    d = pd.read_csv(DATA, parse_dates=["date"], low_memory=False, dtype={"ref_station_id": str, "candidate_id": str})
    d["is_east"] = (d.region == "east_coast").astype(int)
    d[FEATURES] = d[FEATURES].fillna(0)
    params = json.loads((HERE / "models" / "model_config.json").read_text())["params"]
    rows, sig = [], []
    for kind in ("xgboost", "random_forest"):
        cvs = {}
        for name, feats in SETS.items():
            print(f"  {kind:14s} {name} ({len(feats)} inputs)...", flush=True)
            cv, bt = score_set(d, feats, kind, params[kind])
            cvs[name] = cv
            rows += summarise(name, kind, cv, bt, d)
        sig += paired_bootstrap(kind, cvs)
    res, sg = pd.DataFrame(rows), pd.DataFrame(sig)
    res.to_csv(RESULTS / "feature_set_comparison.csv", index=False)
    sg.to_csv(RESULTS / "feature_set_significance.csv", index=False)
    for f in ("feature_set_comparison.csv", "feature_set_significance.csv"):
        shutil.copy(RESULTS / f, APP / f)
    pd.set_option("display.width", 220)
    print("\n", res.round(3).to_string(index=False))
    print("\nWith satellite minus without (95% bootstrap range, p = chance the gain is not real):")
    print(sg.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
