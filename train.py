import argparse
import os
import glob
import pandas as pd
import numpy as np
from datetime import datetime
from football_predictor.data import (
    load_dataset, build_examples, MatchRow,
    load_injury_impact, load_player_impact_deltas,
    load_all_competitions_calendar, FEATURE_NAMES,
    CLUB_DATA_DIR, INTERNATIONAL_DATA_DIR, league_result_files, TOP5_CODES, LOWER_DIVISION_CODES,
)
from football_predictor.model import FootballModel

# historical_xg.csv is a separately-sourced dataset from matches.csv and uses
# different spellings for a meaningful number of real top-5-league teams -
# confirmed by measuring the actual lookup hit rate (was 85.2% scoped to
# training-relevant, post-xG-coverage matches; the misses split roughly
# 50/50 between genuinely out-of-scope European-competition opponents and
# fixable name mismatches like these). Maps the xG source's spelling to the
# spelling matches.csv actually uses, so these teams stop silently falling
# back to xG defaults on every match.
_XG_TEAM_NAME_FIXES = {
    "Alaves": "Alavés", "Almeria": "Almería", "Cadiz": "Cádiz",
    "Leganes": "Leganés", "Celta Vigo": "Celta", "Espanyol": "Espanol",
    "Rayo Vallecano": "Vallecano", "Real Oviedo": "Oviedo",
    "Ath Madrid": "Atlético Madrid",
    "Arminia Bielefeld": "Bielefeld", "Borussia M.Gladbach": "Gladbach",
    "Darmstadt": "Darmstadt 98", "FC Cologne": "FC Koln",
    "Greuther Fuerth": "Greuther Fürth", "Hamburger SV": "Hamburg",
    "FC Heidenheim": "Heidenheim", "Hertha Berlin": "Hertha BSC",
    "Mainz 05": "Mainz",
    "Ipswich": "Ipswich Town", "Leeds": "Leeds United", "Luton": "Luton Town",
    "Man United": "Manchester Utd", "Nottingham Forest": "Nott'm Forest",
    "Paris SG": "Paris Saint-Germain", "Parma Calcio 1913": "Parma",
    "Saint-Etienne": "Saint-Étienne",
}

def load_xg_map() -> dict:
    xg_map = {}
    path = f"{CLUB_DATA_DIR}/historical_xg.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            team = _XG_TEAM_NAME_FIXES.get(r["Team"], r["Team"])
            xg_map[f"{r['Date']}_{team}"] = {
                "xg_for": r["xG_For"], "xg_ag": r["xG_Against"],
                "deep_for": r["Deep_For"], "deep_ag": r["Deep_Against"],
                "ppda": r["PPDA"], "opp_ppda": r["Opp_PPDA"]
            }
    return xg_map

def load_ss_rating_map() -> dict:
    ss_map = {}
    path = f"{CLUB_DATA_DIR}/sofascore_ratings.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            ss_map[f"{r['date']}_{r['home_team']}"] = (r['home_rating'], r['away_rating'])
    return ss_map

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--injuries-file", default=f"{CLUB_DATA_DIR}/injuries.csv")
    parser.add_argument("--data-file", default=None)
    parser.add_argument("--history-file", default=None)
    parser.add_argument("--model-out", default=None)
    parser.add_argument("--with-lower", action="store_true",
                        help="also load and train on the second divisions (E1, SP2, D2, I2, F2); "
                             "saves to models/club/model_lower.pkl unless --model-out is given")
    args = parser.parse_args()

    data_file = args.data_file or f"{CLUB_DATA_DIR}/matches.csv"
    history_file = args.history_file or data_file
    model_out = args.model_out or ("models/club/model_lower.pkl" if args.with_lower else "models/club/model.pkl")
    train_codes = list(TOP5_CODES) + (list(LOWER_DIVISION_CODES) if args.with_lower else [])

    if not os.path.exists(data_file):
        # Optional FBref all-competitions file: only feeds the fixture-congestion
        # calendar. predict.py runs without it, so training can too.
        print(f"⚠️  {data_file} not found - training without the all-competitions calendar.")

    print("📂 Loading League matches for history building...")
    history_matches = []
    if os.path.exists(f"{CLUB_DATA_DIR}/matches.csv"):
        from football_predictor.data import load_fbref_matches
        history_matches = load_fbref_matches(f"{CLUB_DATA_DIR}/matches.csv")

    print("📂 Loading high-quality league matches from data/club/top5...")
    league_matches = []
    league_files = league_result_files(include_lower=args.with_lower)
    for path in league_files:
        league_matches.extend(load_dataset(path))

    all_matches_map = {}
    for m in history_matches + league_matches:
        all_matches_map[f"{m.date.strftime('%Y-%m-%d')}_{m.home_team}"] = m
    
    all_matches = sorted(list(all_matches_map.values()), key=lambda match: match.date)
    
    print(f"🧠 Building examples from {len(all_matches)} matches (All-Competition Aware)...")
    xg_map = load_xg_map()
    inj_map = load_injury_impact(args.injuries_file)
    imp_map = load_player_impact_deltas()
    calendar = load_all_competitions_calendar(history_file)
    ss_map = load_ss_rating_map()
    
    examples, state = build_examples(all_matches, xg_data=xg_map, ss_ratings=ss_map, injury_data=inj_map, impact_data=imp_map, all_comp_calendar=calendar)

    training_examples = [ex for ex in examples if ex.match.league_code in train_codes
                         and ex.result_target in ("H", "D", "A")]  # skip abandoned matches with no score
    print(f"✨ Training on {len(training_examples)} high-quality league examples.")

    if len(training_examples) < 2:
        print("not enough training examples to fit a model")
        return

    model = FootballModel(feature_names=FEATURE_NAMES)
    
    # Train-test split for performance reporting. Chronological (last N
    # examples), not shuffled, so this is a genuine time-respecting holdout.
    # Capped at 500 rather than 50 - the previous cap made this a ~50-match
    # readout, too small to trust to within a few points either way.
    test_n = max(1, min(500, max(10, len(training_examples) // 5)))
    if test_n >= len(training_examples):
        test_n = max(1, len(training_examples) - 1)
    train_ex = training_examples[:-test_n]
    test_ex = training_examples[-test_n:]
    
    print(f"🚀 Training stacked ensemble on {len(train_ex)} matches...")
    model.fit(train_ex)
    
    # Report OOS
    from sklearn.metrics import accuracy_score, log_loss
    if test_ex:
        X_test = np.array([[ex.features[n] for n in model.feature_names] for ex in test_ex])
        y_test = model.label_encoder.transform([ex.result_target for ex in test_ex])
        res_probs = model.result_model.predict_proba(X_test)
        res_preds = model.result_model.predict(X_test)
        
        mkt_probs = FootballModel.market_proba_batch(test_ex)
        print("\n📊 Out-of-Sample Performance:")
        print(f"  Result Winner Accuracy: {accuracy_score(y_test, res_preds)*100:.2f}%  (bookmakers {accuracy_score(y_test, mkt_probs.argmax(1))*100:.2f}%)")
        print(f"  Result Winner Log Loss: {log_loss(y_test, res_probs):.4f}  (bookmakers {log_loss(y_test, mkt_probs, labels=[0, 1, 2]):.4f})")
        
        # Goal Accuracy Breakdown
        print("  Goal Markets Accuracy (All vs High Confidence):")
        for m in model.markets:
            def get_target(m_key, ex):
                h, a = ex.match.home_goals, ex.match.away_goals
                if m_key == "o15": return 1 if (h + a) > 1.5 else 0
                if m_key == "o25": return 1 if (h + a) > 2.5 else 0
                if m_key == "o35": return 1 if (h + a) > 3.5 else 0
                if m_key == "btts": return 1 if (h > 0 and a > 0) else 0
                if m_key == "h_score": return 1 if h > 0 else 0
                if m_key == "a_score": return 1 if a > 0 else 0
                if m_key == "h_o15": return 1 if h > 1.5 else 0
                if m_key == "a_o15": return 1 if a > 1.5 else 0
                return 0
                
            y_m = np.array([get_target(m, ex) for ex in test_ex])
            # Meta-probabilities - must match what the blender was actually
            # trained on (model.py now uses the Dixon-Coles-corrected joint
            # pmf, not independent-Poisson products; this was still using the
            # old formula, silently testing the blender off-distribution).
            from football_predictor.model import _dc_joint_pmf, _market_prob_from_pmf
            class_probs = model.sub_models[m].predict_proba(X_test)[:, 1]
            h_lambdas = np.maximum(0.1, model.home_goal_model.predict(X_test))
            a_lambdas = np.maximum(0.1, model.away_goal_model.predict(X_test))
            pois_probs = np.array([
                _market_prob_from_pmf(_dc_joint_pmf(hl, al, model.rho), m)
                for hl, al in zip(h_lambdas, a_lambdas)
            ])
            X_meta = np.column_stack([class_probs, pois_probs])
            final_probs = model.market_blenders[m].predict_proba(X_meta)[:, 1]
            
            preds = (final_probs > 0.5).astype(int)
            acc_all = accuracy_score(y_m, preds)
            # Proper scoring rules - accuracy alone can't show a calibration
            # improvement (e.g. Dixon-Coles) that doesn't flip the argmax
            # pick. Brier: 0=perfect, 0.25=uninformative coin-flip.
            brier = float(np.mean((final_probs - y_m) ** 2))
            ll = log_loss(y_m, final_probs, labels=[0, 1])

            # High confidence
            high_mask = (final_probs > 0.88) | (final_probs < 0.12)
            if high_mask.any():
                y_high = y_m[high_mask]
                preds_high = (final_probs[high_mask] > 0.5).astype(int)
                acc_high = accuracy_score(y_high, preds_high)
                print(f"    - {m:<8}: All={acc_all*100:.1f}% | 🔥 High Conf={acc_high*100:.1f}% | Brier={brier:.4f} | LogLoss={ll:.4f}")
            else:
                print(f"    - {m:<8}: All={acc_all*100:.1f}% | (No high conf) | Brier={brier:.4f} | LogLoss={ll:.4f}")

        # DNB OOS
        dnb_test = [ex for ex in test_ex if ex.dnb_target is not None]
        if dnb_test:
            X_dnb = np.array([[ex.features[n] for n in model.feature_names] for ex in dnb_test])
            y_dnb = np.array([ex.dnb_target for ex in dnb_test])
            dnb_preds = model.dnb_model.predict(X_dnb)
            dnb_probs = model.dnb_model.predict_proba(X_dnb)
            print(f"  Home/Away (draws excluded) Accuracy: {accuracy_score(y_dnb, dnb_preds)*100:.2f}%")
            print(f"  Home/Away (draws excluded) Log Loss: {log_loss(y_dnb, dnb_probs):.4f}")

    # Betting blender: must be fit on predictions for matches the model did
    # not train on, otherwise it learns to trust an overfit model. Train a
    # calibration model on everything except the most recent ~season, predict
    # that season, and fit the blender on those out-of-sample predictions.
    cal_n = min(1800, len(training_examples) // 4)
    cal_ex = training_examples[-cal_n:]
    print(f"\n🚀 Calibration model for the betting blender (holding out the last {cal_n} matches)...")
    cal_model = FootballModel(feature_names=FEATURE_NAMES)
    cal_model.fit(training_examples[:-cal_n], fit_markets=True)  # markets needed for the over/under blend
    y_cal = cal_model.label_encoder.transform([ex.result_target for ex in cal_ex])

    # Final refit on all matches
    print(f"\n🚀 Final refit on all {len(training_examples)} matches for production...")
    model.fit(training_examples)
    w = model.fit_bet_blender(
        cal_model.predict_result_proba_batch(cal_ex),
        FootballModel.market_proba_batch(cal_ex),
        y_cal,
    )
    print(f"✅ Betting blender fit on {cal_n} out-of-sample matches: model weight {w:.2f}, market weight {1-w:.2f}")
    y_over = np.array([int(ex.match.home_goals + ex.match.away_goals > 2) for ex in cal_ex])
    w_ou = model.fit_ou_blender(cal_model.predict_o25_batch(cal_ex), FootballModel.o25_market_batch(cal_ex), y_over)
    print(f"✅ Over/under 2.5 blender fit out of sample: model weight {w_ou:.2f}, market weight {1-w_ou:.2f}")
    model.save(model_out)
    print(f"\n✅ Model saved to {model_out}")

if __name__ == "__main__":
    from scipy.stats import poisson
    main()
