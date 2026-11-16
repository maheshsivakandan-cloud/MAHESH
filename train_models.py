"""
Train and evaluate the flood-risk models for "Predictive Flood Risk Analysis with Machine Learning in Malaysia".

    python train_models.py

Answers the three research questions:
  RQ1  feature importance (permutation importance on held-out year blocks)
  RQ2  Random Forest and XGBoost vs a rainfall-threshold baseline and a climatology baseline
  RQ3  year-block CV vs a random split, cross-coast transfer, and backtests on Dec 2014 Kelantan
       and Dec 2021 Klang Valley (never used for training)

Evaluation protocol (the same for every model, so the comparison is fair):
  * Outer CV: leave one year-block out (cv_fold 1..5).
  * Inside each outer training set, an inner leave-one-block-out CV picks the hyperparameters
    (by PR-AUC) and one alarm threshold per coast (max F1). The outer test block is never seen.
  * Final models are refit on the whole train_pool and applied to the two backtest windows.

Outputs: models/, results/ (metrics tables) and app_data/ (what the Streamlit app reads; also usable in Power BI).
"""
import json
import sys
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "flood_dataset_workspace"
DATA = DATA_DIR / "malaysia_flood_dataset_2010_2024_v2.csv"
MODELS, RESULTS, APP = HERE / "models", HERE / "results", HERE / "app_data"
for p in (MODELS, RESULTS, APP):
    p.mkdir(exist_ok=True)

TARGET = "flood_next_day"
SEED = 42
FEATURE_GROUPS = {
    "District rainfall": ["rain_mm", "rain_lag1_mm", "rain_3d_mm", "rain_7d_mm", "rain_14d_mm", "rain_30d_mm",
                          "rain_max_7d_mm", "api_k090", "rain_pct_rank"],
    "Rain intensity": ["rain_max_1h_mm", "rain_max_3h_mm", "rain_max_3h_7d_mm"],
    # NASA IMERG / CHIRPS satellite rainfall (add_satellite_rain.py): added after the Nov 2026 ablation showed
    # east-coast PR-AUC 0.53 -> 0.60 with no look-ahead (local day t uses the UTC day ending 08:00 on day t)
    "Satellite rainfall": ["rain_imerg_mm", "imerg_3d_mm", "imerg_7d_mm", "imerg_max_7d_mm", "imerg_api_k090",
                           "rain_chirps_mm"],
    "Catchment rainfall": ["catch_rain_mm", "catch_rain_lag1_mm", "catch_rain_3d_mm", "catch_rain_7d_mm",
                           "catch_rain_14d_mm", "catch_rain_30d_mm", "catch_api_k090"],
    "River discharge": ["discharge_m3s", "discharge_lag1_m3s", "discharge_change_1d", "discharge_max_3d_m3s",
                        "discharge_ratio_to_median"],
    "Weather": ["temp_mean_c", "rh_mean_pct", "wind_max_kmh"],
    "Terrain": ["elev_centroid_m", "elev_mean_m", "relief_m", "slope_centroid_deg", "catchment_area_km2",
                "catchment_mean_elev_m", "catchment_mean_slope_deg", "catchment_pct_steep", "local_mean_elev_m",
                "local_mean_slope_deg", "local_pct_flat"],
    "Season & region": ["month", "doy", "ne_monsoon", "is_east"],
    "Flood history": ["past_flood_days_365d"],   # past_flood_events_total left out: a cumulative count since 2010
                                                # mostly tracks the growth of online news reporting
}
FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]
GROUP_OF = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
# Tested in the ablation but not used by the final models: with only 17 districts, a fixed per-district value acts
# as a district identifier, and adding these lowered cross-validated skill (results/ablation_metrics.csv).
EXTRA_GROUPS = {"Exposure & urbanisation": ["pop_density_km2", "district_area_km2", "dist_to_river_km"]}

XGB_GRID = [dict(max_depth=d, scale_pos_weight=w) for d in (3, 5) for w in (10, 40)]
RF_GRID = [dict(min_samples_leaf=l) for l in (3, 15)]


# ----------------------------------------------------------------------------- models
def make_model(kind, params):
    if kind == "xgboost":
        return XGBClassifier(n_estimators=400, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             tree_method="hist", eval_metric="aucpr", n_jobs=-1, random_state=SEED, **params)
    return RandomForestClassifier(n_estimators=300, max_features="sqrt", class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=SEED, **params)


class RainThreshold:
    """Baseline 1: alarm when 7-day rain is in the top tail of the district's own climatology."""
    def fit(self, X, y, sample_weight=None, units=None):
        self.ref = {u: np.sort(X.loc[units == u, "rain_7d_mm"].values) for u in np.unique(units)}
        return self

    def score(self, X, units):
        out = np.zeros(len(X))
        for u, ref in self.ref.items():
            m = units == u
            out[m] = np.searchsorted(ref, X.loc[m, "rain_7d_mm"].values, side="right") / len(ref)
        return out


class Climatology:
    """Baseline 2: historical flood frequency of the district in that calendar month."""
    def fit(self, X, y, sample_weight=None, units=None):
        t = pd.DataFrame({"u": units, "m": X["month"].values, "y": y})
        self.rate = t.groupby(["u", "m"]).y.mean().to_dict()
        return self

    def score(self, X, units):
        return np.array([self.rate.get((u, m), 0.0) for u, m in zip(units, X["month"].values)])


def fit_score(kind, params, Xa, ya, wa, ua, Xb, ub):
    """Fit on a, return scores for b."""
    if kind == "rain_threshold":
        return RainThreshold().fit(Xa, ya, units=ua).score(Xb, ub), None
    if kind == "climatology":
        return Climatology().fit(Xa, ya, units=ua).score(Xb, ub), None
    m = make_model(kind, params).fit(Xa, ya, sample_weight=wa)
    return m.predict_proba(Xb)[:, 1], m


def best_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    i = int(np.nanargmax(f[:-1])) if len(t) else 0
    return float(t[i]) if len(t) else 0.5


def region_thr(y, s, reg):
    """Alarm threshold per coast: west-coast floods are 15x rarer, so one pooled threshold never fires there."""
    return {r: best_threshold(y[reg == r], s[reg == r]) for r in ("east_coast", "west_coast")}


def thr_rows(thr, reg):
    return np.array([thr[r] for r in reg])


# ----------------------------------------------------------------------------- metrics
def metrics(y, s, thr, events=None):
    yhat = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    out = dict(n=len(y), positives=int(y.sum()), threshold=thr if np.isscalar(thr) else np.nan,
               precision=precision_score(y, yhat, zero_division=0), recall=recall_score(y, yhat, zero_division=0),
               f1=f1_score(y, yhat, zero_division=0),
               roc_auc=roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan,
               pr_auc=average_precision_score(y, s) if y.sum() else np.nan, tp=tp, fp=fp, fn=fn, tn=tn)
    if events is not None:
        ev = pd.DataFrame({"e": events, "y": y, "a": yhat})[y == 1].groupby("e").a.max()
        out.update(events=len(ev), events_detected=int(ev.sum()), event_recall=ev.mean() if len(ev) else np.nan)
    return out


def by_region(df, s, thr, label):
    rows = []
    for reg, m in [("all", np.ones(len(df), bool)), ("east_coast", df.region.values == "east_coast"),
                   ("west_coast", df.region.values == "west_coast")]:
        rows.append({**label, "region": reg,
                     **metrics(df[TARGET].values[m], s[m], thr if np.isscalar(thr) else thr[m],
                               df.target_event_uid.values[m])})
    return rows


STATIC = FEATURE_GROUPS["Terrain"] + EXTRA_GROUPS["Exposure & urbanisation"] + ["is_east"]


def export_live_reference(d):
    """What live.py needs to build features from forecast data the same way as the training data."""
    sys.path.insert(0, str(DATA_DIR))
    import upgrade_to_v2 as U                                  # same catchment sampling grid as fix_v2.py

    first = d.drop_duplicates("unit_id").set_index("unit_id")
    first[["district", "region", "lat", "lon", "discharge_cell_lat", "discharge_cell_lon"] + STATIC].to_csv(
        APP / "unit_static.csv")
    tp = d[d.split == "train_pool"]
    q = np.linspace(0, 1, 1001)
    clim = {u: {"rain_q": np.quantile(g.rain_mm, q).round(2).tolist(),
                "rain7_q": np.quantile(g.rain_7d_mm, q).round(2).tolist(),
                "discharge_median": float(g.discharge_m3s.median())} for u, g in tp.groupby("unit_id")}
    (APP / "climatology.json").write_text(json.dumps(clim))
    geo = json.loads((DATA_DIR / "catchments_v2.geojson").read_text())
    pts = {}
    for f in geo["features"]:
        rings = [[np.array(r) for r in poly] for poly in f["geometry"]["coordinates"]]
        step = 0.25 if f["properties"]["catchment_area_km2"] < 3000 else U.CATCH_RAIN_STEP
        pts[f["properties"]["unit_id"]] = U.grid_inside(rings, step, 10 ** 6, aligned=True).round(3).tolist()
    (APP / "catchment_points.json").write_text(json.dumps(pts))


# ----------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    d = pd.read_csv(DATA, parse_dates=["date"], low_memory=False, dtype={"ref_station_id": str, "candidate_id": str})
    d["is_east"] = (d.region == "east_coast").astype(int)
    d[FEATURES] = d[FEATURES].fillna(0)
    for g in list(EXTRA_GROUPS):                              # only first-day lags are missing
        if all(c in d for c in EXTRA_GROUPS[g]):
            d[EXTRA_GROUPS[g]] = d[EXTRA_GROUPS[g]].fillna(0)
        else:                                                 # e.g. satellite rain not downloaded yet
            print(f"  (skipping '{g}': columns not in the dataset)")
            EXTRA_GROUPS.pop(g)
    use = d.use_for_training == 1
    tr = d[(d.split == "train_pool") & use].reset_index(drop=True)
    X, y, w, u, f = tr[FEATURES], tr[TARGET].astype(int).values, tr.sample_weight.values, tr.unit_id.values, tr.cv_fold.values
    rg = tr.region.values
    print(f"Training pool: {len(tr):,} rows, {y.sum()} positives ({y.mean():.2%})")

    kinds = {"rain_threshold": [{}], "climatology": [{}], "random_forest": RF_GRID, "xgboost": XGB_GRID}
    oof = {k: np.zeros(len(tr)) for k in kinds}
    thr_fold, chosen, cv_rows, perm = {}, {k: [] for k in kinds}, [], []

    # ---- nested year-block CV (RQ2)
    for k in sorted(np.unique(f)):
        te, trn = f == k, f != k
        inner = sorted(np.unique(f[trn]))
        for kind, grid in kinds.items():
            best = None
            for params in grid:
                s_in = np.zeros(trn.sum())
                for j in inner:
                    a, b = f[trn] != j, f[trn] == j
                    s_in[b], _ = fit_score(kind, params, X[trn][a], y[trn][a], w[trn][a], u[trn][a], X[trn][b], u[trn][b])
                ap = average_precision_score(y[trn], s_in)
                if best is None or ap > best[0]:
                    best = (ap, params, region_thr(y[trn], s_in, rg[trn]))
            _, params, thr = best
            s, model = fit_score(kind, params, X[trn], y[trn], w[trn], u[trn], X[te], u[te])
            oof[kind][te] = s
            thr_fold[(kind, k)] = thr
            chosen[kind].append(params)
            cv_rows += by_region(tr[te], s, thr_rows(thr, rg[te]), dict(model=kind, scheme="year_block_cv", fold=int(k)))
            if kind == "xgboost":                              # RQ1: importance on unseen years
                pi = permutation_importance(model, X[te], y[te], scoring="average_precision", n_repeats=3,
                                            random_state=SEED, n_jobs=1)
                perm.append(pi.importances_mean)
            print(f"  fold {k} {kind:15s} params={params} thr=east {thr['east_coast']:.3f} / west {thr['west_coast']:.3f} "
                  f"({time.time() - t0:.0f}s)")

    # pooled out-of-fold scores, each fold judged with its own (inner-CV) threshold
    for kind in kinds:
        alarm = np.zeros(len(tr), int)
        for k in np.unique(f):
            alarm[f == k] = oof[kind][f == k] >= thr_rows(thr_fold[(kind, k)], rg[f == k])
        tr[f"alarm_{kind}"] = alarm
        tr[f"p_{kind}"] = oof[kind]
        for reg, m in [("all", np.ones(len(tr), bool)), ("east_coast", tr.is_east.values == 1),
                       ("west_coast", tr.is_east.values == 0)]:
            # threshold column = 0.5 marks "fold-specific thresholds"; scores via alarm vector
            row = metrics(y[m], alarm[m].astype(float), 0.5, tr.target_event_uid.values[m])
            row.update(roc_auc=roc_auc_score(y[m], oof[kind][m]), pr_auc=average_precision_score(y[m], oof[kind][m]),
                       threshold=np.nan)
            cv_rows.append(dict(model=kind, scheme="year_block_cv", fold="pooled", region=reg, **row))
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(RESULTS / "cv_metrics.csv", index=False)

    # ---- final models on the whole train_pool
    final_params = {k: max(chosen[k], key=chosen[k].count) for k in kinds}
    final_thr = {k: {r: float(np.median([thr_fold[(k, j)][r] for j in np.unique(f)])) for r in ("east_coast", "west_coast")}
                 for k in kinds}
    final = {}
    for kind in kinds:
        if kind == "rain_threshold":
            final[kind] = RainThreshold().fit(X, y, units=u)
        elif kind == "climatology":
            final[kind] = Climatology().fit(X, y, units=u)
        else:
            final[kind] = make_model(kind, final_params[kind]).fit(X, y, sample_weight=w)
    final["xgboost"].save_model(MODELS / "xgboost_final.json")
    joblib.dump(final["random_forest"], MODELS / "random_forest_final.joblib", compress=3)
    json.dump({"features": FEATURES, "feature_groups": FEATURE_GROUPS, "params": final_params,
               "thresholds": final_thr}, open(MODELS / "model_config.json", "w"), indent=2)

    def score_final(kind, df):
        m = final[kind]
        if kind in ("rain_threshold", "climatology"):
            return m.score(df[FEATURES], df.unit_id.values)
        return m.predict_proba(df[FEATURES])[:, 1]

    # ---- backtests (RQ3)
    bt_rows, ev_rows = [], []
    for split, region, a, z in [("backtest_2014_kelantan", "east_coast", "2014-12-01", "2015-01-15"),
                                ("backtest_2021_klang", "west_coast", "2021-12-10", "2022-01-10")]:
        b = d[(d.split == split) & use].reset_index(drop=True)
        for kind in kinds:
            s = score_final(kind, b)
            al = s >= thr_rows(final_thr[kind], b.region.values)
            bt_rows += by_region(b, s, thr_rows(final_thr[kind], b.region.values), dict(model=kind, scheme=split))
            for e, g in b.assign(s=s, al=al)[b[TARGET] == 1].groupby("target_event_uid"):
                unit = g.unit_id.iloc[0]
                first_flood = g.date.min()            # date t whose next day floods
                hist = b[(b.unit_id == unit) & (b.date <= first_flood) & (b.date > first_flood - pd.Timedelta(days=7))]
                hist_al = hist.date[score_final(kind, hist) >= final_thr[kind][g.region.iloc[0]]]
                ev_rows.append(dict(scheme=split, model=kind, event=e, unit_id=unit, district=g.district.iloc[0],
                                    region=g.region.iloc[0], flood_days=len(g), days_alarmed=int(g.al.sum()),
                                    detected=bool(g.al.any()), onset_alarm=bool(len(hist_al) > 0),
                                    lead_days=int((first_flood - hist_al.min()).days) + 1 if len(hist_al) else 0,
                                    max_prob=float(g.s.max())))
    pd.DataFrame(bt_rows).to_csv(RESULTS / "backtest_metrics.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(RESULTS / "backtest_events.csv", index=False)

    # ---- RQ3: random split (what most studies do) vs year blocks
    rs_rows = []
    idx_a, idx_b = train_test_split(np.arange(len(tr)), test_size=0.2, stratify=y, random_state=SEED)
    for kind in ("xgboost", "random_forest", "rain_threshold"):
        params = final_params[kind]
        s_in = np.zeros(len(idx_a))
        for a, b in StratifiedKFold(4, shuffle=True, random_state=SEED).split(idx_a, y[idx_a]):
            ia, ib = idx_a[a], idx_a[b]
            s_in[b], _ = fit_score(kind, params, X.iloc[ia], y[ia], w[ia], u[ia], X.iloc[ib], u[ib])
        thr = region_thr(y[idx_a], s_in, rg[idx_a])
        s, _ = fit_score(kind, params, X.iloc[idx_a], y[idx_a], w[idx_a], u[idx_a], X.iloc[idx_b], u[idx_b])
        rs_rows += by_region(tr.iloc[idx_b], s, thr_rows(thr, rg[idx_b]), dict(model=kind, scheme="random_split"))
    # ---- RQ3: train on one coast, test on the other
    for src, dst in (("east_coast", "west_coast"), ("west_coast", "east_coast")):
        a, b = tr.region.values == src, tr.region.values == dst
        s_in = np.zeros(a.sum())
        for j in np.unique(f[a]):
            ia, ib = f[a] != j, f[a] == j
            s_in[ib], _ = fit_score("xgboost", final_params["xgboost"], X[a][ia], y[a][ia], w[a][ia], u[a][ia],
                                    X[a][ib], u[a][ib])
        thr = best_threshold(y[a], s_in)
        s, _ = fit_score("xgboost", final_params["xgboost"], X[a], y[a], w[a], u[a], X[b], u[b])
        rs_rows.append(dict(model="xgboost", scheme=f"train_{src}_test_{dst}", region=dst,
                            **metrics(y[b], s, thr, tr.target_event_uid.values[b])))
    pd.DataFrame(rs_rows).to_csv(RESULTS / "generalisation_metrics.csv", index=False)

    # ---- RQ1: feature-group ablation (threshold-free PR-AUC, final XGBoost settings, same year blocks)
    variants = {"All model features": FEATURES}
    variants.update({f"Without {g.lower()}": [x for x in FEATURES if x not in fs] for g, fs in FEATURE_GROUPS.items()})
    variants.update({f"With {g.lower()} added": FEATURES + fs for g, fs in EXTRA_GROUPS.items()})
    ab_rows = []
    for name, feats in variants.items():
        s = np.zeros(len(tr))
        for k in np.unique(f):
            m = make_model("xgboost", final_params["xgboost"]).fit(tr.loc[f != k, feats], y[f != k], sample_weight=w[f != k])
            s[f == k] = m.predict_proba(tr.loc[f == k, feats])[:, 1]
        for reg in ("east_coast", "west_coast"):
            mm = rg == reg
            ab_rows.append(dict(variant=name, region=reg, n_features=len(feats),
                                pr_auc=average_precision_score(y[mm], s[mm]), roc_auc=roc_auc_score(y[mm], s[mm])))
        print(f"  ablation: {name:45s} east PR-AUC {ab_rows[-2]['pr_auc']:.3f}  west {ab_rows[-1]['pr_auc']:.3f}")
    pd.DataFrame(ab_rows).to_csv(RESULTS / "ablation_metrics.csv", index=False)

    # ---- RQ1: importance
    imp = pd.DataFrame({"feature": FEATURES, "group": [GROUP_OF[x] for x in FEATURES],
                        "permutation_pr_auc_drop": np.mean(perm, axis=0),
                        "xgb_gain": pd.Series(final["xgboost"].get_booster().get_score(importance_type="gain"))
                        .reindex(FEATURES).fillna(0).values,
                        "rf_impurity": final["random_forest"].feature_importances_})
    imp["xgb_gain"] /= imp.xgb_gain.sum()
    imp.sort_values("permutation_pr_auc_drop", ascending=False).to_csv(RESULTS / "feature_importance.csv", index=False)

    # ---- app / Power BI data: out-of-fold scores for train_pool rows, final-model scores for backtests
    keep = ["date", "unit_id", "district", "state", "basin", "region", "lat", "lon", "split", "cv_fold",
            "use_for_training", "label_status", "flood", TARGET, "target_event_uid", "rain_mm", "rain_7d_mm",
            "catch_rain_7d_mm", "rain_max_3h_mm", "discharge_m3s", "discharge_ratio_to_median", "rh_mean_pct",
            "temp_mean_c", "api_k090"]
    pred = d[keep].copy()
    for kind in kinds:
        pred[f"p_{kind}"] = np.nan
        pred[f"alarm_{kind}"] = np.nan
    key = ["date", "unit_id"]
    pt = tr[key + [f"p_{k}" for k in kinds] + [f"alarm_{k}" for k in kinds]]
    pred = pred.drop(columns=pt.columns[2:]).merge(pt, on=key, how="left")
    rest = pred[f"p_xgboost"].isna()
    for kind in kinds:                                         # backtests, excluded/unverified days
        s = score_final(kind, d.set_index(key).loc[pd.MultiIndex.from_frame(pred.loc[rest, key])].reset_index())
        pred.loc[rest, f"p_{kind}"] = s
        pred.loc[rest, f"alarm_{kind}"] = (s >= thr_rows(final_thr[kind], pred.loc[rest, "region"].values)).astype(int)
    pred["score_source"] = np.where(rest, "final_model", "out_of_fold")
    pred.sort_values(key).to_csv(APP / "predictions.csv", index=False, float_format="%.4f")
    for name in ("catchments_v2.geojson", "spatial_units.csv", "flood_events.csv"):
        shutil.copy(DATA_DIR / name, APP / name)
    for name in ("cv_metrics.csv", "backtest_metrics.csv", "backtest_events.csv", "generalisation_metrics.csv",
                 "feature_importance.csv", "ablation_metrics.csv"):
        shutil.copy(RESULTS / name, APP / name)
    shutil.copy(MODELS / "model_config.json", APP / "model_config.json")
    shutil.copy(MODELS / "xgboost_final.json", APP / "xgboost_final.json")
    shutil.copy(DATA_DIR / "districts.geojson", APP / "districts.geojson")
    export_live_reference(d)

    # ---- summary
    pooled = cv[(cv.fold == "pooled")].pivot_table(index="model", columns="region", values=["f1", "pr_auc", "event_recall"])
    print("\nYear-block CV (pooled):\n", pooled.round(3))
    bt = pd.DataFrame(bt_rows)
    print("\nBacktests:\n", bt[bt.region != "all"].pivot_table(index="model", columns=["scheme", "region"],
                                                               values=["recall", "precision", "f1"]).round(3))
    print("\nTop features:\n", imp.sort_values("permutation_pr_auc_drop", ascending=False).head(10)[
        ["feature", "group", "permutation_pr_auc_drop"]].round(4).to_string(index=False))
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
