"""
Feature Importance Pruning Script
===================================
Trains a quick XGBoost on your full dataset, ranks all features by importance,
identifies dead-weight features (importance < 0.3%), and produces a cleaned
FEATURE_NAMES list ready to paste back into data.py.

Run from your project root:
    python3 prune_features.py

Output:
    - feature_importance.csv  — full ranked importance table
    - pruned_feature_names.txt — cleaned list ready to paste into data.py
"""

import os
import sys
import glob
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from football_predictor.data import (
        load_dataset, build_examples, load_injury_impact,
        load_player_impact_deltas, load_all_competitions_calendar,
        FEATURE_NAMES
    )
except ImportError as e:
    print(f"❌ Could not import football_predictor: {e}")
    sys.exit(1)


def load_xg_map() -> dict:
    xg_map = {}
    if os.path.exists("data/club/historical_xg.csv"):
        df = pd.read_csv("data/club/historical_xg.csv")
        for _, r in df.iterrows():
            xg_map[f"{r['Date']}_{r['Team']}"] = {
                "xg_for": r["xG_For"], "xg_ag": r["xG_Against"],
                "deep_for": r["Deep_For"], "deep_ag": r["Deep_Against"],
                "ppda": r["PPDA"], "opp_ppda": r["Opp_PPDA"]
            }
    return xg_map


def load_ss_map() -> dict:
    ss_map = {}
    if os.path.exists("data/club/sofascore_ratings.csv"):
        df = pd.read_csv("data/club/sofascore_ratings.csv")
        for _, r in df.iterrows():
            ss_map[f"{r['date']}_{r['home_team']}"] = (r['home_rating'], r['away_rating'])
    return ss_map


def main():
    print("📂 Loading matches...")
    history_matches = []
    if os.path.exists("matches_new.csv"):
        from football_predictor.data import load_fbref_matches
        history_matches = load_fbref_matches("matches_new.csv")

    league_files = glob.glob("data/club/top5/**/*.csv", recursive=True)
    league_matches = []
    for path in league_files:
        league_matches.extend(load_dataset(path))

    all_matches_map = {}
    for m in history_matches + league_matches:
        all_matches_map[f"{m.date.strftime('%Y-%m-%d')}_{m.home_team}"] = m
    all_matches = sorted(all_matches_map.values(), key=lambda x: x.date)
    print(f"📦 Loaded {len(all_matches)} matches")

    xg_map   = load_xg_map()
    ss_map   = load_ss_map()
    inj_map  = load_injury_impact("data/club/injuries.csv")
    imp_map  = load_player_impact_deltas()
    calendar = load_all_competitions_calendar()

    print("🔧 Building examples...")
    examples, _ = build_examples(
        all_matches, xg_data=xg_map, ss_ratings=ss_map,
        injury_data=inj_map, impact_data=imp_map, all_comp_calendar=calendar
    )
    examples = [ex for ex in examples if ex.match.league_code in ["E0","D1","SP1","I1","F1"]]
    print(f"✅ {len(examples)} training examples")

    # Build feature matrix
    X = np.array([[ex.features[n] for n in FEATURE_NAMES] for ex in examples])
    le = LabelEncoder()
    y = le.fit_transform([ex.result_target for ex in examples])
    weights = np.array([ex.weight for ex in examples])

    # Quick XGBoost — fast settings, just for importance ranking
    # We use more trees than default to get stable importance estimates,
    # but keep depth shallow and learning rate moderate for speed.
    print("\n🚀 Training XGBoost for feature importance (this takes ~2 minutes)...")
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        tree_method="hist",
        eval_metric="mlogloss",
        verbosity=0,
    )
    xgb.fit(X, y, sample_weight=weights)

    # Build importance DataFrame
    importance = pd.Series(xgb.feature_importances_, index=FEATURE_NAMES)
    importance = importance.sort_values(ascending=False)
    importance_df = pd.DataFrame({
        "feature": importance.index,
        "importance": importance.values,
        "importance_pct": importance.values * 100,
        "cumulative_pct": importance.values.cumsum() * 100
    })

    # Save full table
    importance_df.to_csv("feature_importance.csv", index=False)
    print("\n📊 Top 20 features:")
    print("-" * 55)
    for _, row in importance_df.head(20).iterrows():
        bar = "█" * int(row["importance_pct"] * 5)
        print(f"  {row['feature']:<35} {row['importance_pct']:>5.2f}%  {bar}")

    # Identify dead-weight features
    # Threshold: features contributing less than 0.3% of total importance.
    # Think of it like a team selection — players getting less than 0.3% of
    # game time aren't contributing; they're just taking up squad space and
    # potentially confusing the manager's game plan.
    THRESHOLD = 0.003  # 0.3%
    dead = importance_df[importance_df["importance"] < THRESHOLD]
    keep = importance_df[importance_df["importance"] >= THRESHOLD]

    print(f"\n🗑️  Dead-weight features (importance < 0.3%) — {len(dead)} features:")
    print("-" * 55)
    for _, row in dead.iterrows():
        print(f"  ❌ {row['feature']:<35} {row['importance_pct']:>5.3f}%")

    print(f"\n✅ Keeping {len(keep)} features (from {len(FEATURE_NAMES)} total)")
    print(f"   Cumulative importance retained: {keep['importance'].sum()*100:.1f}%")

    # Write pruned feature list
    pruned = list(keep["feature"])
    with open("pruned_feature_names.txt", "w") as f:
        f.write("# Paste this into FEATURE_NAMES in data.py\n")
        f.write("# Generated by prune_features.py\n\n")
        f.write("FEATURE_NAMES = [\n")
        for feat in pruned:
            f.write(f'    "{feat}",\n')
        f.write("]\n")

    print("\n📁 Files saved:")
    print("   feature_importance.csv    — full ranked table")
    print("   pruned_feature_names.txt  — cleaned FEATURE_NAMES list")
    print("\n⚠️  Before applying the pruned list:")
    print("   1. Review dead-weight features — some may be semantically important")
    print("      even if XGBoost isn't using them (e.g. injury flags with sparse data)")
    print("   2. Retrain and compare OOS accuracy before committing to the pruned list")
    print("   3. If accuracy drops, restore the dropped features one by one to find which matters")


if __name__ == "__main__":
    main()
