#!/usr/bin/env python3
"""
5-Season Walk-Forward Out-of-Sample Backtester
=============================================
Performs an expanding-window walk-forward backtest across European Top-5 leagues
(Premier League, La Liga, Bundesliga, Serie A, Ligue 1) from 2022 to 2027.

Discipline:
  - Strictly temporal (no lookahead bias).
  - Train on historical seasons -> Out-of-sample test on the next season.
  - Measures 1X2 Accuracy, Log Loss, Brier Score, DNB, Goal markets,
    and confidence-tier accuracy.
"""

from __future__ import annotations
import os
import sys
import glob
import json
import argparse
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from football_predictor.data import (
    load_fbref_matches, load_dataset, build_examples,
    load_injury_impact, load_player_impact_deltas,
    load_all_competitions_calendar, CLUB_DATA_DIR, FEATURE_NAMES,
    league_result_files, LOWER_DIVISION_CODES,
)
from football_predictor.model import (
    FootballModel, _dc_joint_pmf, _market_prob_from_pmf, _fit_dc_rho
)

LEAGUE_MAP = {
    "E0": "Premier League",
    "SP1": "La Liga",
    "D1": "Bundesliga",
    "I1": "Serie A",
    "F1": "Ligue 1",
}

SEASONS_INFO = [
    {"name": "2022/2023", "start": datetime(2022, 7, 1), "end": datetime(2023, 6, 30)},
    {"name": "2023/2024", "start": datetime(2023, 7, 1), "end": datetime(2024, 6, 30)},
    {"name": "2024/2025", "start": datetime(2024, 7, 1), "end": datetime(2025, 6, 30)},
    {"name": "2025/2026", "start": datetime(2025, 7, 1), "end": datetime(2026, 6, 30)},
    {"name": "2026/2027", "start": datetime(2026, 7, 1), "end": datetime(2027, 6, 30)},
]

def load_all_matches(include_lower: bool = False):
    print("📂 Ingesting historical results and Top-5 league seasons...")
    history_matches = []
    if os.path.exists(f"{CLUB_DATA_DIR}/matches.csv"):
        history_matches = load_fbref_matches(f"{CLUB_DATA_DIR}/matches.csv")

    league_matches = []
    for f in league_result_files(include_lower):
        league_matches.extend(load_dataset(f))

    all_matches_map = {}
    for m in history_matches + league_matches:
        if m.league_code in LEAGUE_MAP or m.league_code in LOWER_DIVISION_CODES:
            all_matches_map[f"{m.date.strftime('%Y-%m-%d')}_{m.home_team}"] = m

    all_matches = sorted(list(all_matches_map.values()), key=lambda m: m.date)
    print(f"  -> Ingested {len(all_matches)} Top-5 league matches.")
    return all_matches

def load_xg_map() -> dict:
    xg_map = {}
    path = f"{CLUB_DATA_DIR}/historical_xg.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            xg_map[f"{r['Date']}_{r['Team']}"] = {
                "xg_for": r["xG_For"], "xg_ag": r["xG_Against"],
                "deep_for": r["Deep_For"], "deep_ag": r["Deep_Against"],
                "ppda": r["PPDA"], "opp_ppda": r["Opp_PPDA"]
            }
    return xg_map

def run_walk_forward(seasons_to_test: list[str] | None = None):
    all_matches = load_all_matches()
    xg_map = load_xg_map()
    inj_map = load_injury_impact(f"{CLUB_DATA_DIR}/injuries.csv")
    imp_map = load_player_impact_deltas()
    calendar = load_all_competitions_calendar(f"{CLUB_DATA_DIR}/matches.csv")

    print("🧠 Pre-computing chronological feature pipeline...")
    examples, _ = build_examples(
        all_matches,
        xg_data=xg_map,
        injury_data=inj_map,
        impact_data=imp_map,
        all_comp_calendar=calendar
    )

    valid_examples = [
        ex for ex in examples
        if ex.result_target is not None and ex.match.league_code in LEAGUE_MAP
    ]
    print(f"  -> Total valid evaluated matches: {len(valid_examples)}")

    windows = []

    for season in SEASONS_INFO:
        s_name = season["name"]
        if seasons_to_test and s_name not in seasons_to_test:
            continue

        start_dt = season["start"]
        end_dt = season["end"]

        train_ex = [ex for ex in valid_examples if ex.match.date < start_dt]
        test_ex = [ex for ex in valid_examples if start_dt <= ex.match.date < end_dt]

        if len(train_ex) < 500 or len(test_ex) < 30:
            print(f"⚠️ Skipping {s_name}: insufficient training ({len(train_ex)}) or test ({len(test_ex)}) matches.")
            continue

        print("\n" + "=" * 80)
        print(f"🏆 EVALUATING OUT-OF-SAMPLE SEASON: {s_name}")
        print(f"   Train Window: Matches prior to {start_dt.date()} (N={len(train_ex)})")
        print(f"   Test Window:  {start_dt.date()} to {end_dt.date()} (N={len(test_ex)})")
        print("=" * 80)

        # Train a fresh model with Scaled Logistic Regression
        model = FootballModel(feature_names=FEATURE_NAMES)
        model.fit(train_ex, fit_markets=False)

        X_test = np.array([[ex.features[n] for n in FEATURE_NAMES] for ex in test_ex])
        y_test = model.label_encoder.transform([ex.result_target for ex in test_ex])
        target_map = {name: idx for idx, name in enumerate(model.label_encoder.classes_)}
        idx_to_name = {idx: name for idx, name in enumerate(model.label_encoder.classes_)}

        # 1. 1X2 Probabilities & Accuracy
        res_probs = model.result_model.predict_proba(X_test)
        res_preds = model.result_model.predict(X_test)

        acc = accuracy_score(y_test, res_preds)
        ll = log_loss(y_test, res_probs, labels=[0, 1, 2])

        # Brier Score (multi-class)
        one_hot_y = np.zeros_like(res_probs)
        for i, val in enumerate(y_test):
            one_hot_y[i, val] = 1.0
        brier = float(np.mean((res_probs - one_hot_y) ** 2))

        # 2. Confidence Tiers
        max_probs = res_probs.max(axis=1)
        high_mask = max_probs >= 0.70
        elite_mask = max_probs >= 0.85

        high_acc = float(accuracy_score(y_test[high_mask], res_preds[high_mask])) if high_mask.sum() > 0 else 0.0
        elite_acc = float(accuracy_score(y_test[elite_mask], res_preds[elite_mask])) if elite_mask.sum() > 0 else 0.0

        # 3. Home/away model with draws excluded
        dnb_test = [(i, ex) for i, ex in enumerate(test_ex) if ex.dnb_target is not None]
        dnb_acc = 0.0
        dnb_ll = 0.0
        if dnb_test:
            dnb_idxs = [t[0] for t in dnb_test]
            X_dnb = X_test[dnb_idxs]
            y_dnb = np.array([t[1].dnb_target for t in dnb_test])
            dnb_preds = model.dnb_model.predict(X_dnb)
            dnb_probs = model.dnb_model.predict_proba(X_dnb)
            dnb_acc = float(accuracy_score(y_dnb, dnb_preds))
            dnb_ll = float(log_loss(y_dnb, dnb_probs))

        # 4. Goal Expectation (Poisson Dixon-Coles)
        h_lam = np.maximum(0.1, model.home_goal_model.predict(X_test))
        a_lam = np.maximum(0.1, model.away_goal_model.predict(X_test))

        def get_goal_target(m_key, ex):
            h, a = ex.match.home_goals, ex.match.away_goals
            if m_key == "o15": return 1 if (h + a) > 1.5 else 0
            if m_key == "o25": return 1 if (h + a) > 2.5 else 0
            if m_key == "btts": return 1 if (h > 0 and a > 0) else 0
            return 0

        goal_metrics = {}
        for mkt in ["o15", "o25", "btts"]:
            y_m = np.array([get_goal_target(mkt, ex) for ex in test_ex])
            pois_probs = np.array([
                _market_prob_from_pmf(_dc_joint_pmf(hl, al, model.rho), mkt)
                for hl, al in zip(h_lam, a_lam)
            ])
            preds = (pois_probs > 0.5).astype(int)
            goal_metrics[mkt] = {
                "acc": float(accuracy_score(y_m, preds)),
                "brier": float(np.mean((pois_probs - y_m) ** 2)),
            }

        # League breakdown
        league_results = {}
        for code, name in LEAGUE_MAP.items():
            l_idxs = [i for i, ex in enumerate(test_ex) if ex.match.league_code == code]
            if l_idxs:
                l_acc = float(accuracy_score(y_test[l_idxs], res_preds[l_idxs]))
                l_ll = float(log_loss(y_test[l_idxs], res_probs[l_idxs], labels=[0, 1, 2]))
                league_results[name] = {
                    "matches": len(l_idxs),
                    "accuracy": round(l_acc * 100, 2),
                    "log_loss": round(l_ll, 4),
                }

        season_report = {
            "season": s_name,
            "train_size": len(train_ex),
            "test_size": len(test_ex),
            "result_accuracy": round(acc * 100, 2),
            "result_log_loss": round(ll, 4),
            "result_brier": round(brier, 4),
            "high_conf_acc": round(high_acc * 100, 2) if high_mask.sum() > 0 else None,
            "high_conf_count": int(high_mask.sum()),
            "elite_conf_acc": round(elite_acc * 100, 2) if elite_mask.sum() > 0 else None,
            "elite_conf_count": int(elite_mask.sum()),
            "dnb_accuracy": round(dnb_acc * 100, 2) if dnb_test else None,
            "dnb_log_loss": round(dnb_ll, 4) if dnb_test else None,
            "goals": {k: {"accuracy": round(v["acc"] * 100, 2), "brier": round(v["brier"], 4)} for k, v in goal_metrics.items()},
            "leagues": league_results,
        }
        windows.append(season_report)

        # Print Season Summary
        print(f"📊 Accuracy: {acc*100:5.2f}% | LogLoss: {ll:.4f} | Brier: {brier:.4f}")
        if high_mask.sum() > 0:
            print(f"🔥 High-Conf (>70%): {high_acc*100:5.2f}% (N={high_mask.sum()})")
        if elite_mask.sum() > 0:
            print(f"🌟 Elite-Tier (>85%): {elite_acc*100:5.2f}% (N={elite_mask.sum()})")
        if dnb_test:
            print(f"🛡️ Draws excluded:   {dnb_acc*100:5.2f}% | LogLoss: {dnb_ll:.4f}")
    # Overall Summary (weighted by matches / picks per season)
    n_test = sum(w["test_size"] for w in windows) or 1
    n_high = sum(w["high_conf_count"] for w in windows)
    overall = {
        "test_matches": n_test,
        "result_accuracy": round(sum(w["result_accuracy"] * w["test_size"] for w in windows) / n_test, 2),
        "result_log_loss": round(sum(w["result_log_loss"] * w["test_size"] for w in windows) / n_test, 4),
        "high_conf_count": n_high,
        "high_conf_acc": round(sum((w["high_conf_acc"] or 0) * w["high_conf_count"] for w in windows) / n_high, 2) if n_high else None,
    }

    full_report = {
        "timestamp": datetime.now().isoformat(),
        "total_seasons": len(windows),
        "overall": overall,
        "seasons": windows,
    }

    report_path = "backtest_5seasons_report.json"
    with open(report_path, "w") as f:
        json.dump(full_report, f, indent=2)
    print("\n" + "=" * 80)
    print(f"✅ Full 5-Season Walk-Forward Backtest completed and saved to {report_path}")
    print(f"   Out-of-sample matches:         {overall['test_matches']}")
    print(f"   Result accuracy:               {overall['result_accuracy']:.2f}%")
    print(f"   Result log loss:               {overall['result_log_loss']:.4f}")
    if overall["high_conf_acc"] is not None:
        print(f"   High-confidence accuracy:      {overall['high_conf_acc']:.2f}% (N={overall['high_conf_count']})")
    print("=" * 80)
    return full_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 5-season walk-forward backtest")
    parser.parse_args()
    run_walk_forward()
