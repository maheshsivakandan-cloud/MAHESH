"""
Extra evaluation on the out-of-fold predictions written by train_models.py (no retraining needed).

    python evaluate_extra.py

1. Confidence intervals and significance (proposal H2: "significantly better than a simple threshold").
   Cluster bootstrap: whole district-years are resampled, because flood days come in multi-day runs and are not
   independent. Gives 95% intervals for F1, precision, recall and PR-AUC, and the difference XGBoost minus each
   baseline with a one-sided bootstrap p-value. An exact McNemar test on daily alarms is added for reference.
2. Calibration: does a predicted probability of p mean a flood about p of the time? Reliability table and Brier score.

Outputs: results/significance.csv, results/calibration.csv (copied to app_data/).
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
RESULTS, APP = HERE / "results", HERE / "app_data"
MODELS = {"xgboost": "XGBoost", "random_forest": "Random Forest", "rain_threshold": "Rainfall rule",
          "climatology": "Seasonal average"}
N_BOOT, N_BOOT_AP, SEED = 2000, 500, 42


def f1_parts(tp, fp, fn):
    p = tp / np.maximum(tp + fp, 1)
    r = tp / np.maximum(tp + fn, 1)
    return p, r, 2 * p * r / np.maximum(p + r, 1e-12)


def significance(d):
    rows = []
    rng = np.random.default_rng(SEED)
    for region, g in d.groupby("region"):
        g = g.assign(cluster=g.unit_id + "_" + g.date.dt.year.astype(str))
        clusters = g.cluster.unique()
        idx = {c: i for i, c in enumerate(clusters)}
        cid = g.cluster.map(idx).values
        y = g.flood_next_day.values.astype(int)
        # per-cluster confusion counts for every model -> bootstrap F1 by summing resampled clusters
        counts = {}
        for m in MODELS:
            a = g[f"alarm_{m}"].values.astype(int)
            counts[m] = np.stack([np.bincount(cid, (a == 1) & (y == 1), len(clusters)),
                                  np.bincount(cid, (a == 1) & (y == 0), len(clusters)),
                                  np.bincount(cid, (a == 0) & (y == 1), len(clusters))])
        draws = rng.integers(0, len(clusters), size=(N_BOOT, len(clusters)))
        weights = np.stack([np.bincount(dr, minlength=len(clusters)) for dr in draws])    # N_BOOT x clusters
        boot = {}
        for m, c in counts.items():
            tp, fp, fn = weights @ c[0], weights @ c[1], weights @ c[2]
            boot[m] = f1_parts(tp, fp, fn)
        # PR-AUC needs row-level scores: fewer draws
        ap = {m: [] for m in ("xgboost", "rain_threshold", "random_forest", "climatology")}
        rows_of = [np.flatnonzero(cid == i) for i in range(len(clusters))]
        for dr in draws[:N_BOOT_AP]:
            ix = np.concatenate([rows_of[i] for i in dr])
            if y[ix].sum() == 0:
                continue
            for m in ap:
                ap[m].append(average_precision_score(y[ix], g[f"p_{m}"].values[ix]))
        for m in MODELS:
            tp, fp, fn = (c.sum() for c in counts[m])
            p, r, f = f1_parts(tp, fp, fn)
            row = dict(region=region, model=m, positives=int(y.sum()), clusters=len(clusters),
                       f1=f, f1_lo=np.percentile(boot[m][2], 2.5), f1_hi=np.percentile(boot[m][2], 97.5),
                       precision=p, precision_lo=np.percentile(boot[m][0], 2.5), precision_hi=np.percentile(boot[m][0], 97.5),
                       recall=r, recall_lo=np.percentile(boot[m][1], 2.5), recall_hi=np.percentile(boot[m][1], 97.5),
                       pr_auc=average_precision_score(y, g[f"p_{m}"]),
                       pr_auc_lo=np.percentile(ap[m], 2.5), pr_auc_hi=np.percentile(ap[m], 97.5))
            if m != "xgboost":
                diff = boot["xgboost"][2] - boot[m][2]
                dap = np.array(ap["xgboost"]) - np.array(ap[m])
                ax, am = g.alarm_xgboost.values == y, g[f"alarm_{m}"].values == y
                b, c = int((ax & ~am).sum()), int((~ax & am).sum())        # days only XGBoost / only baseline got right
                row.update(f1_diff_vs_xgb=f - boot_point(counts["xgboost"]),
                           xgb_minus_model_f1=boot_point(counts["xgboost"]) - f,
                           diff_lo=np.percentile(diff, 2.5), diff_hi=np.percentile(diff, 97.5),
                           p_value_f1=(np.sum(diff <= 0) + 1) / (len(diff) + 1),
                           xgb_minus_model_pr_auc=average_precision_score(y, g.p_xgboost) - row["pr_auc"],
                           p_value_pr_auc=(np.sum(dap <= 0) + 1) / (len(dap) + 1),
                           mcnemar_xgb_only=b, mcnemar_model_only=c,
                           mcnemar_p=binomtest(b, b + c, 0.5).pvalue if b + c else np.nan)
                row.pop("f1_diff_vs_xgb")
            rows.append(row)
    return pd.DataFrame(rows)


def boot_point(c):
    return f1_parts(*(x.sum() for x in c))[2]


def calibration(d):
    bins = [0, .02, .05, .1, .2, .3, .5, .7, .9, 1.0001]
    rows = []
    for region, g in d.groupby("region"):
        for m in [x for x in ("xgboost", "xgboost_cal", "random_forest") if f"p_{x}" in g]:
            p, y = g[f"p_{m}"].clip(0, 1), g.flood_next_day
            cut = pd.cut(p, bins, right=False)
            t = pd.DataFrame({"p": p, "y": y, "bin": cut}).groupby("bin", observed=True).agg(
                days=("y", "size"), floods=("y", "sum"), mean_predicted=("p", "mean"), observed_rate=("y", "mean"))
            brier = float(np.mean((p - y) ** 2))
            ref = float(np.mean((y.mean() - y) ** 2))
            for b, r in t.iterrows():
                rows.append(dict(region=region, model=m, bin=str(b), days=int(r.days), floods=int(r.floods),
                                 mean_predicted=r.mean_predicted, observed_rate=r.observed_rate,
                                 brier=brier, brier_skill=1 - brier / ref))
    return pd.DataFrame(rows)


def add_calibrated(d):
    """Isotonic calibration of XGBoost probabilities, per coast.
    Evaluation is cross-fitted: each year block is calibrated with a mapping fitted on the other blocks' out-of-fold
    scores. The final mapping (fitted on all out-of-fold scores) is saved for the app as a lookup table."""
    out = d.copy()
    out["p_xgboost_cal"] = np.nan
    tables = []
    for region, g in d.groupby("region"):
        for k in g.cv_fold.unique():
            a, b = g[g.cv_fold != k], g[g.cv_fold == k]
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(a.p_xgboost, a.flood_next_day)
            out.loc[b.index, "p_xgboost_cal"] = iso.predict(b.p_xgboost)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(g.p_xgboost, g.flood_next_day)
        grid = np.round(np.linspace(0, 1, 201), 3)
        tables.append(pd.DataFrame({"region": region, "p_raw": grid, "p_calibrated": iso.predict(grid)}))
    pd.concat(tables).to_csv(APP / "calibration_map.csv", index=False)
    return out


def rain_comparison():
    """Storm totals from each rain source next to the gauge reports in event_gauge_benchmark.csv."""
    data = HERE.parent / "flood_dataset_workspace" / "malaysia_flood_dataset_2010_2024_v2.csv"
    cols = ["date", "unit_id", "rain_mm", "rain_imerg_mm", "rain_chirps_mm"]
    try:
        d = pd.read_csv(data, usecols=cols, parse_dates=["date"])
    except ValueError:                                         # satellite rain not added yet
        return
    storms = [("Kuala Krai, 21-23 Dec 2014 (3 days)", "K05", "2014-12-21", "2014-12-23", "sum", 1295.0),
              ("Klang, Dec 2021 wettest day", "W01", "2021-12-16", "2021-12-19", "max", 316.0)]
    rows = []
    for name, u, a, z, how, gauge in storms:
        s = d[(d.unit_id == u) & d.date.between(a, z)]
        for col, src in [("rain_mm", "ERA5 (model inputs)"), ("rain_chirps_mm", "CHIRPS (satellite + gauges)"),
                         ("rain_imerg_mm", "IMERG (satellite)")]:
            rows.append(dict(storm=name, source=src, mm=float(getattr(s[col], how)())))
        rows.append(dict(storm=name, source="Rain gauge (reported)", mm=gauge))
    pd.DataFrame(rows).to_csv(APP / "rain_comparison.csv", index=False)
    print("\nStorm rain by source:\n", pd.DataFrame(rows).pivot(index="storm", columns="source", values="mm").round(0))


def main():
    rain_comparison()
    d = pd.read_csv(APP / "predictions.csv", parse_dates=["date"])
    d = d[(d.split == "train_pool") & (d.use_for_training == 1) & (d.score_source == "out_of_fold")]
    sig = significance(d)
    sig.to_csv(RESULTS / "significance.csv", index=False)
    d = add_calibrated(d)
    cal = calibration(d)
    cal.to_csv(RESULTS / "calibration.csv", index=False)
    for f in ("significance.csv", "calibration.csv"):
        shutil.copy(RESULTS / f, APP / f)

    pd.set_option("display.width", 200)
    show = sig.assign(model=sig.model.map(MODELS))
    print("F1 with 95% bootstrap intervals (district-year clusters):")
    for _, r in show.iterrows():
        extra = (f" | XGBoost - this = {r.xgb_minus_model_f1:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}], "
                 f"p = {r.p_value_f1:.4f}; PR-AUC p = {r.p_value_pr_auc:.4f}; McNemar p = {r.mcnemar_p:.2g}"
                 if r.model != "XGBoost" else "")
        print(f"  {r.region:10s} {r.model:16s} F1 {r.f1:.3f} [{r.f1_lo:.3f}, {r.f1_hi:.3f}]  "
              f"PR-AUC {r.pr_auc:.3f} [{r.pr_auc_lo:.3f}, {r.pr_auc_hi:.3f}]{extra}")
    print("\nCalibration, east coast (raw vs calibrated XGBoost):")
    print(cal[(cal.region == "east_coast") & cal.model.str.startswith("xgboost")][
        ["model", "bin", "days", "floods", "mean_predicted", "observed_rate", "brier_skill"]].round(3).to_string(index=False))
    print("\nBrier skill score (above 0 = better than always predicting the base rate):")
    print(cal.drop_duplicates(["region", "model"])[["region", "model", "brier", "brier_skill"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
