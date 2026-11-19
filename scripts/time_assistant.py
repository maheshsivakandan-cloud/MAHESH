"""
Times the flood assistant outside Streamlit: context size, time to first words and total time per question.
Run from the project folder with a key in .streamlit/secrets.toml:   python scripts/time_assistant.py
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import chat  # noqa: E402
import official  # noqa: E402
from live import risk_index, risk_level  # noqa: E402

APP = HERE / "app_data"
QUESTIONS = sys.argv[1:] or ["Which districts flood most often?",
                             "Any flash flood in Shah Alam this month?",
                             "What was the rain in Kota Bharu on 2025-11-22?"]


def load():
    pred = pd.read_csv(APP / "predictions.csv", parse_dates=["date"])
    t = {n: pd.read_csv(APP / f"{n}.csv") for n in
         ("cv_metrics", "backtest_metrics", "backtest_events", "generalisation_metrics", "feature_importance",
          "flood_events", "unit_static")}
    for n in ("significance", "early_warning", "recent_flood_reports", "jps_river_status", "flood_news_candidates"):
        f = APP / f"{n}.csv"
        t[n] = pd.read_csv(f) if f.exists() else pd.DataFrame()
    cfg = json.loads((APP / "model_config.json").read_text())
    thr = pred.region.map(cfg["thresholds"]["xgboost"])
    pred["p"] = pred.p_xgboost
    pred["index"], pred["level"] = risk_index(pred.p, thr), risk_level(pred.p, thr)
    daily = pd.read_csv(APP / "daily_since_2025.csv", parse_dates=["date"])
    t["daily"], t["daily_status"] = daily, {}
    return pred, t, cfg, pd.concat([pred, daily], ignore_index=True)


def main():
    pred, t, cfg, hist = load()
    a = time.time()
    lv = official.river_levels()
    info = {"warnings": official.warnings(), "rivers": (lv, official.river_summary(lv), "now"),
            "forecasts": official.forecasts_all(pred.drop_duplicates("district").district.tolist())}
    print(f"official data: {time.time() - a:.1f} s")
    a = time.time()
    ctx = chat.build_context(pred, t, cfg, None, None, info)
    print(f"context: {len(ctx):,} characters (~{len(ctx) // 4:,} tokens), built in {time.time() - a:.2f} s")
    tools = chat.make_tools(hist, t["flood_events"], t["recent_flood_reports"])
    for q in QUESTIONS:
        a = time.time()
        first, out = None, []
        for piece in chat.ask_stream(q, [], ctx, tools):
            if first is None:
                first = time.time() - a
            out.append(piece)
        print(f"\nQ: {q}\n   first words {first:.1f} s, total {time.time() - a:.1f} s, model {chat._WORKING.get(chat.api_key())}")
        print("   " + "".join(out)[:300].replace("\n", " "))


if __name__ == "__main__":
    main()
