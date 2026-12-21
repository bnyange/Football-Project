from __future__ import annotations
import argparse
import os
import glob
import pandas as pd
import numpy as np
from datetime import datetime
from scipy.stats import poisson
from football_predictor.data import (
    load_dataset, build_fixture_examples, build_examples,
    load_injury_impact, load_player_impact_deltas,
    load_all_competitions_calendar,
    CLUB_DATA_DIR, INTERNATIONAL_DATA_DIR, league_result_files,
)
from football_predictor.model import FootballModel

def load_ss_rating_map() -> dict:
    ss_map = {}
    path = f"{CLUB_DATA_DIR}/sofascore_ratings.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            ss_map[f"{r['date']}_{r['home_team']}"] = (r['home_rating'], r['away_rating'])
    return ss_map

def load_xg_map() -> dict:
    xg_map = {}
    path = f"{CLUB_DATA_DIR}/historical_xg.csv"
    if os.path.exists(path):
        import pandas as pd
        df = pd.read_csv(path)
        for _, r in df.iterrows(): 
            xg_map[f"{r['Date']}_{r['Team']}"] = {
                "xg_for": r["xG_For"], "xg_ag": r["xG_Against"],
                "deep_for": r["Deep_For"], "deep_ag": r["Deep_Against"],
                "ppda": r["PPDA"], "opp_ppda": r["Opp_PPDA"]
            }
    return xg_map

def load_history_and_state(
    injuries_file: str | None,
    cutoff_date: datetime,
    history_file: str = "data/club/matches.csv",
    include_lower: bool = False,
):
    injury_map = load_injury_impact(injuries_file) if injuries_file else {}
    impact_map = load_player_impact_deltas()
    all_comp_calendar = load_all_competitions_calendar(history_file)
    ss_map = load_ss_rating_map()
    xg_map = load_xg_map()

    # All-Competition Aware history building
    history_matches = []
    if os.path.exists(f"{CLUB_DATA_DIR}/matches.csv"):
        from football_predictor.data import load_fbref_matches
        history_matches = load_fbref_matches(f"{CLUB_DATA_DIR}/matches.csv")

    league_matches = []
    league_files = league_result_files(include_lower=include_lower)
    for path in league_files:
        league_matches.extend(load_dataset(path))
    
    all_matches_map = {}
    for m in history_matches + league_matches:
        # Honest Mode: Only include matches that happened BEFORE our first fixture
        if m.date < cutoff_date:
            all_matches_map[f"{m.date.strftime('%Y-%m-%d')}_{m.home_team}"] = m
    
    all_matches = sorted(list(all_matches_map.values()), key=lambda match: match.date)
    print(f"📊 Building pre-match history from {len(all_matches)} historical results...")
    _, state = build_examples(all_matches, xg_data=xg_map, ss_ratings=ss_map, injury_data=injury_map, impact_data=impact_map, all_comp_calendar=all_comp_calendar)
    return state, injury_map, impact_map, all_comp_calendar

def poisson_probability(k: int, lamb: float) -> float:
    return poisson.pmf(k, lamb)

def get_score_matrix(home_expectancy: float, away_expectancy: float, max_goals: int = 6):
    matrix = np.zeros((max_goals + 1, max_goals + 1))
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            prob = poisson_probability(h, home_expectancy) * poisson_probability(a, away_expectancy)
            matrix[h, a] = prob
    return matrix

def load_best_prices(fixtures_path: str | None) -> dict:
    """Best price across bookmakers (MaxH/MaxD/MaxA) per fixture, if the file has them."""
    import csv
    from football_predictor.data import canonical_team_name, _open_csv_text
    prices = {}
    if not fixtures_path or not os.path.exists(fixtures_path):
        return prices
    for r in csv.DictReader(_open_csv_text(fixtures_path)):
        try:
            key = (canonical_team_name(r["HomeTeam"]), canonical_team_name(r["AwayTeam"]))
            prices[key] = {c: float(r[f"Max{c}"]) for c in "HDA" if r.get(f"Max{c}")}
        except (KeyError, ValueError):
            continue
    return prices

def append_bet_log(path: str, value_bets: list) -> int:
    """Append value bets (one row per selection, de-duplicated) for later CLV checks."""
    import csv
    fields = ["logged_at", "date", "league", "home", "away", "selection", "blend_prob",
              "avg_odds", "best_odds", "edge", "best_book"]
    existing = set()
    if os.path.exists(path):
        with open(path, newline="") as f:
            rd = csv.DictReader(f)
            old_rows, old_fields = list(rd), rd.fieldnames or []
        existing = {(r["date"], r["home"], r["away"], r["selection"]) for r in old_rows}
        if old_fields != fields:  # older log without best_book: rewrite it with the new header
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, restval="")
                w.writeheader()
                w.writerows({k: r.get(k, "") for k in fields} for r in old_rows)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_rows = []
    for edge, m, label, code, p, avg_odds, odds, book in value_bets:
        key = (m.date.strftime("%Y-%m-%d"), m.home_team, m.away_team, code)
        if key in existing:
            continue
        new_rows.append({"logged_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "date": key[0],
                         "league": m.league_code, "home": m.home_team, "away": m.away_team, "selection": code,
                         "blend_prob": f"{p:.4f}", "avg_odds": f"{avg_odds:.2f}", "best_odds": f"{odds:.2f}",
                         "edge": f"{edge:.4f}", "best_book": book})
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        w.writerows(new_rows)
    return len(new_rows)

def fetch_live_fixtures(dest_path: str = f"{CLUB_DATA_DIR}/fixtures_live.csv") -> str:
    import urllib.request
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    url = "https://football-data.co.uk/fixtures.csv"
    headers = {"User-Agent": "Mozilla/5.0"}
    req = urllib.request.Request(url, headers=headers)
    print(f"📥 Downloading latest live fixtures from {url}...")
    with urllib.request.urlopen(req) as resp, open(dest_path, "wb") as f:
        f.write(resp.read())
    print(f"✅ Saved live fixtures to {dest_path}")
    return dest_path

def main():
    parser = argparse.ArgumentParser(description="Predict football match outcomes, goal markets and likely scorelines.")
    parser.add_argument("--model", default=None, help="Path to saved model.pkl (default: models/club/model.pkl)")
    parser.add_argument("--fixtures", default=None, help="Path to fixtures CSV (default: data/club/fixtures.csv)")
    parser.add_argument("--match", default=None, help="Predict a single match, e.g. 'Arsenal vs Chelsea'")
    parser.add_argument("--home", default=None, help="Home team name for single match")
    parser.add_argument("--away", default=None, help="Away team name for single match")
    parser.add_argument("--league", "--div", dest="league", default=None, help="League code (e.g. E0, SP1, D1, I1, F1)")
    parser.add_argument("--odds", nargs=3, type=float, default=None, help="Optional pre-match market prices (Home Draw Away), used only as market-implied probability features")
    parser.add_argument("--date", default=None, help="Match date in YYYY-MM-DD (default: today)")
    parser.add_argument("--referee", default="Unknown", help="Referee name if known")
    parser.add_argument("--fetch-live", action="store_true", help="Download latest fixtures from football-data.co.uk")
    parser.add_argument("--injuries-file", default=f"{CLUB_DATA_DIR}/injuries.csv")
    parser.add_argument("--history-file", default=None)
    parser.add_argument("--limit", type=int, default=100, help="Max fixtures to show")
    parser.add_argument("--min-edge", type=float, default=0.03, help="Minimum blended edge to list a value bet (default 0.03)")
    parser.add_argument("--max-odds", type=float, default=6.0, help="Ignore value bets above these odds (default 6.0)")
    parser.add_argument("--bet-log", default=f"{CLUB_DATA_DIR}/bet_log.csv", help="CSV the value bets are appended to (for closing-line tracking)")
    parser.add_argument("--no-log", action="store_true", help="Do not write value bets to the bet log")
    parser.add_argument("--lower-model", default=None, help="Model for second-division fixtures (default: models/club/model_lower.pkl, from train.py --with-lower)")
    parser.add_argument("--no-lower", action="store_true", help="Skip second-division fixtures")
    parser.add_argument("--odds-api", action="store_true", help="Fetch live best prices from The Odds API (needs ODDS_API_KEY)")
    parser.add_argument("--odds-regions", default="uk,eu", help="The Odds API bookmaker regions (each region costs 1 credit per market per league)")
    parser.add_argument("--scorers", action="store_true", help="List each team's most likely goalscorers (needs data/club/players from scripts/download_espn_players.py)")
    parser.add_argument("--lineups", action="store_true", help="With --scorers: use ESPN's confirmed lineups when published (about an hour before kick-off)")
    parser.add_argument("--no-draw-bets", action="store_true", help="Leave draws out of the value-bet list")
    args = parser.parse_args()

    if args.model is None:
        args.model = "models/club/model.pkl"
    history_file = args.history_file or f"{CLUB_DATA_DIR}/matches.csv"

    if args.fetch_live:
        args.fixtures = fetch_live_fixtures()
    elif args.fixtures is None and not (args.match or (args.home and args.away)):
        args.fixtures = f"{CLUB_DATA_DIR}/fixtures.csv"

    single_match_mode = bool(args.match or (args.home and args.away))

    if single_match_mode:
        if args.match:
            parts = [p.strip() for p in args.match.replace(" - ", " vs ").split(" vs ")]
            if len(parts) != 2:
                print("❌ Error: --match format should be 'HomeTeam vs AwayTeam'")
                return
            home_t, away_t = parts[0], parts[1]
        else:
            home_t, away_t = args.home, args.away

        from football_predictor.data import canonical_team_name, MatchRow
        match_date = datetime.strptime(args.date, "%Y-%m-%d") if args.date else datetime.now()
        h_odds, d_odds, a_odds = (args.odds if args.odds and len(args.odds) == 3 else (2.0, 3.2, 3.5))

        # Auto-detect league from known team names if not provided
        league_code = args.league
        if not league_code:
            league_code = "E0"
            h_clean = canonical_team_name(home_t).lower()
            for cand_code, clubs in [
                ("SP1", ["real madrid", "barcelona", "ath madrid", "sevilla", "betis", "sociedad", "valencia", "villarreal", "athletic"]),
                ("D1", ["bayern munich", "dortmund", "leverkusen", "rb leipzig", "stuttgart", "frankfurt", "wolfsburg", "gladbach"]),
                ("I1", ["inter", "milan", "juventus", "napoli", "roma", "lazio", "atalanta", "fiorentina", "torino"]),
                ("F1", ["paris sg", "psg", "marseille", "monaco", "lyon", "lille", "lens", "rennes", "nice"]),
                ("E0", ["arsenal", "chelsea", "liverpool", "man city", "man united", "tottenham", "newcastle", "aston villa"]),
            ]:
                if any(c in h_clean for c in clubs):
                    league_code = cand_code
                    break

        fixtures = [
            MatchRow(
                date=match_date,
                home_team=canonical_team_name(home_t),
                away_team=canonical_team_name(away_t),
                home_goals=0,
                away_goals=0,
                result="",
                home_odds=float(h_odds),
                draw_odds=float(d_odds),
                away_odds=float(a_odds),
                home_sot=0,
                away_sot=0,
                league_code=league_code,
                referee=args.referee or "Unknown",
            )
        ]
    else:
        if not os.path.exists(args.fixtures):
            print(f"fixture file not found: {args.fixtures}")
            return
        fixtures = load_dataset(args.fixtures, default_league_code="E0")
        if not fixtures:
            print("no valid fixtures found in the fixture file")
            return

    from football_predictor.data import TOP5_CODES, LOWER_DIVISION_CODES
    lower_model_path = args.lower_model or "models/club/model_lower.pkl"
    top5_fx = [f for f in fixtures if single_match_mode or f.league_code in TOP5_CODES]
    lower_fx = [] if single_match_mode else [f for f in fixtures if f.league_code in LOWER_DIVISION_CODES]
    if single_match_mode and fixtures[0].league_code in LOWER_DIVISION_CODES:
        top5_fx, lower_fx = [], fixtures
    groups = []
    if top5_fx:
        groups.append(("Top-five leagues", top5_fx, args.model, False))
    if lower_fx and not args.no_lower:
        if os.path.exists(lower_model_path):
            groups.append(("Second divisions (E1, SP2, D2, I2, F2)", lower_fx, lower_model_path, True))
        else:
            print(f"⚠️  {len(lower_fx)} second-division fixture(s) skipped: no {lower_model_path}. "
                  "Train it with: python train.py --with-lower")
    if not groups:
        print("no fixtures in the supported leagues")
        return

    # Live prices from The Odds API: best price across many bookmakers, used
    # only to judge edges at the price you could actually get (never a feature).
    api_quotes = {}
    if args.odds_api and not single_match_mode:
        from football_predictor import odds_api
        key = odds_api.api_key()
        if not key:
            print("⚠️  --odds-api needs ODDS_API_KEY set (free key: https://the-odds-api.com). Using file prices only.")
        else:
            codes = sorted({f.league_code for _, fx, _, _ in groups for f in fx})
            try:
                events, quota = odds_api.fetch_odds(codes, key, regions=args.odds_regions,
                                                    snapshot_dir=f"{CLUB_DATA_DIR}/odds_snapshots")
                matched = odds_api.match_events([f for _, fx, _, _ in groups for f in fx], events)
                api_quotes = {k: odds_api.summarise_event(ev) for k, ev in matched.items()}
                n_fx = sum(len(fx) for _, fx, _, _ in groups)
                print(f"📡 The Odds API: prices for {len(api_quotes)}/{n_fx} fixtures "
                      f"(credits used {quota.get('last')}, remaining {quota.get('remaining')})")
            except Exception as e:  # network or quota trouble must not stop predictions
                print(f"⚠️  The Odds API request failed ({e}). Using file prices only.")

    def best_quote(m, code, file_price):
        """(odds, bookmaker) - the better of the fixture file's best price and The Odds API's."""
        q = api_quotes.get((m.home_team, m.away_team), {}).get(code)
        if q and q["best"] > (file_price or 0.0):
            return q["best"], q["book"]
        return (file_price or 0.0), ("file best" if file_price else "")

    value_bets = []
    shown = 0
    have_blender = False

    scorer_model, lineup_cache = None, {}
    if args.scorers:
        from football_predictor.scorers import ScorerPredictor, fetch_lineups
        scorer_model = ScorerPredictor()
        if not scorer_model.available:
            print("⚠️  --scorers needs player data: python scripts/download_espn_players.py E0 SP1 D1 I1 F1 --season 2026")
            scorer_model = None

    def print_scorers(m, h_exp, a_exp):
        parts = []
        for team, lam in ((m.home_team, h_exp), (m.away_team, a_exp)):
            lineup = None
            if args.lineups:
                key = (m.league_code, m.date.date())
                if key not in lineup_cache:
                    lineup_cache[key] = fetch_lineups(m.league_code, m.date)
                espn = scorer_model.espn_name(team, m.league_code)
                lineup = lineup_cache[key].get(espn) if espn else None
            preds = scorer_model.predict(team, m.league_code, m.date, lam, lineup=lineup)
            if preds:
                tag = " (confirmed XI)" if lineup else ""
                parts.append(f"  {team}{tag}: " + ", ".join(f"{r.player} {p*100:.0f}%" for r, _, p in preds))
            else:
                parts.append(f"  {team}: no player data")
        print("Anytime goalscorer")
        print("\n".join(parts))
    best_prices = load_best_prices(args.fixtures) if not single_match_mode else {}

    print("\nMatch Predictions")
    print("=" * 80)
    print("Confidence tiers: [HIGH] probability > 82%, [ELITE] probability > 88%")
    print("=" * 80)

    for group_name, group_fixtures, model_path, with_lower in groups:
        if len(groups) > 1:
            print(f"\n#### {group_name}")
        # Second divisions: tested out of sample, the blend did not beat the
        # market (README), so their edges are shown but never listed as bets.
        allow_bets = not with_lower
        model = FootballModel.load(model_path)

        # Find earliest fixture date to prevent data leakage
        min_fixture_date = min(f.date for f in group_fixtures)
        state, injury_map, impact_map, all_comp_calendar = load_history_and_state(
            args.injuries_file if os.path.exists(args.injuries_file) else None,
            cutoff_date=min_fixture_date,
            history_file=history_file,
            include_lower=with_lower,
        )

        fixture_examples = build_fixture_examples(group_fixtures, state, injury_data=injury_map, impact_data=impact_map, all_comp_calendar=all_comp_calendar)
        histories, _, _, _ = state

        # Betting probabilities (model blended with the market, weight fit out of
        # sample). Only meaningful when real bookmaker prices were supplied:
        # load_dataset falls back to 2.0/3.0/3.0 when a fixture has no odds.
        def has_real_odds(m) -> bool:
            if single_match_mode:
                return bool(args.odds)
            return not (m.home_odds == 2.0 and m.draw_odds == 3.0 and m.away_odds == 3.0)
        bet_probs = model.predict_bet_proba_batch(fixture_examples) if fixture_examples else None
        ou_probs = model.predict_ou_bet_batch(fixture_examples) if fixture_examples else None
        have_blender = have_blender or bet_probs is not None
        if bet_probs is None:
            print("⚠️  This model has no betting blender (trained before it existed) - retrain to get value bets.")
        current_date = None

        for i, ex in enumerate(fixture_examples):
            if shown >= args.limit: break
        
            m = ex.match
            if current_date != m.date.date():
                current_date = m.date.date()
                print(f"\n{m.date.strftime('%A, %Y-%m-%d')}")
                print("-" * 80)

            # Probabilities from model
            res_probs = model.predict_result_proba(ex.features)
            dnb_probs = model.predict_dnb_proba(ex.features)
            lambdas = model.predict_goal_lambdas(ex.features)
        
            h_exp, a_expect = lambdas
            matrix = get_score_matrix(h_exp, a_expect)
        
            # Calculate market probabilities - use the model's trained sub-model +
            # Dixon-Coles-corrected blend (was: recomputed independently from the
            # raw score matrix here, silently bypassing everything model.py
            # trains for these markets - the StackingClassifier, calibration,
            # and adaptive blending never actually reached this output).
            prob_a, prob_d, prob_h = res_probs
            prob_o15 = model.predict_market_proba("o15", ex.features)
            prob_o25 = model.predict_market_proba("o25", ex.features)
            prob_btts = model.predict_market_proba("btts", ex.features)
            prob_h_score = model.predict_market_proba("h_score", ex.features)
            prob_a_score = model.predict_market_proba("a_score", ex.features)

            print(f"{m.home_team} vs {m.away_team}")

            # Top 5 scorelines from the Poisson goal model
            flat_matrix = [(h, a, matrix[h, a]) for h in range(7) for a in range(7)]
            top_scores = sorted(flat_matrix, key=lambda x: x[2], reverse=True)[:5]
            print("Top scorelines: " + ", ".join(f"{h}-{a} ({p*100:.1f}%)" for h, a, p in top_scores))

            def tier(prob, elite=0.88, high=0.82):
                return "[ELITE]" if prob > elite else ("[HIGH] " if prob > high else "       ")

            def print_row(name, prob, elite=0.88):
                print(f"  {tier(prob, elite)} {name:<28} {prob*100:>5.1f}%")

            print("Result")
            print_row("Home win", prob_h)
            print_row("Draw", prob_d)
            print_row("Away win", prob_a)
            if bet_probs is not None and has_real_odds(m):
                b_a, b_d, b_h = bet_probs[i]
                print(f"Betting view (model blended with market)   H {b_h*100:.1f}%  D {b_d*100:.1f}%  A {b_a*100:.1f}%")
                best = best_prices.get((m.home_team, m.away_team), {})
                outcomes = [("Home win", "H", b_h, m.home_odds), ("Away win", "A", b_a, m.away_odds)]
                if not args.no_draw_bets:
                    outcomes.append(("Draw", "D", b_d, m.draw_odds))
                quotes = []
                for label, code, p, avg_odds in outcomes:
                    # Edge is judged at the best available price: shopping for the
                    # best bookmaker is worth a few % per bet on its own.
                    best_odds, book = best_quote(m, code, best.get(code, 0.0))
                    odds, book = (best_odds, book) if best_odds > avg_odds else (avg_odds, "average")
                    quotes.append(f"{code} {odds:.2f} ({book})")
                    edge = p * odds - 1
                    if allow_bets and edge >= args.min_edge and odds <= args.max_odds:
                        value_bets.append((edge, m, label, code, p, avg_odds, odds, book))
                if api_quotes:
                    print("Best prices: " + "  ".join(quotes))
            print("Result excluding draws")
            print_row("Home win", dnb_probs, elite=0.75)
            print_row("Away win", 1.0 - dnb_probs, elite=0.75)
            print(f"Goals (expected: {h_exp:.2f} - {a_expect:.2f})")
            print_row("Over 1.5", prob_o15)
            print_row("Over 2.5", prob_o25)
            if ou_probs is not None and not np.isnan(ou_probs[i]):
                p_over = float(ou_probs[i])
                print(f"Betting view over/under 2.5 (blended)      Over {p_over*100:.1f}%  Under {(1-p_over)*100:.1f}%")
                for label, code, p, avg_odds, best_odds in (
                        ("Over 2.5", "O25", p_over, m.over25_odds, m.over25_best),
                        ("Under 2.5", "U25", 1 - p_over, m.under25_odds, m.under25_best)):
                    best_o, book = best_quote(m, code, best_odds)
                    odds, book = (best_o, book) if best_o > (avg_odds or 0.0) else ((avg_odds or 0.0), "average")
                    edge = p * odds - 1
                    # With a ~zero model weight the "blend" is just the market, so
                    # any edge would only be a stray best price - not a bet.
                    if (allow_bets and odds and edge >= args.min_edge and odds <= args.max_odds
                            and getattr(model, "ou_pool_w", 0.0) >= 0.05):
                        value_bets.append((edge, m, label, code, p, avg_odds, odds, book))
            print_row("Both teams score", prob_btts)
            print_row(f"{m.home_team} score", prob_h_score)
            print_row(f"{m.away_team} score", prob_a_score)
            if scorer_model is not None:
                print_scorers(m, h_exp, a_expect)

            # Team specific notes
            h_h = histories.get(m.home_team)
            a_h = histories.get(m.away_team)
            notes = []
            if h_h and a_h:
                h_s = h_h.snapshot(m.date)
                a_s = a_h.snapshot(m.date)
                if h_s['fatigue'] < 4: notes.append(f"rest advantage: {m.away_team}")
                if a_s['fatigue'] < 4: notes.append(f"rest advantage: {m.home_team}")
                # Table gaps come from the fixture's features (snapshot() without
                # leader/bottom points returns 0 gaps, which tagged every team as
                # being in a title race).
                f = ex.features
                if f.get("home_pts_gap_top", 99) < 3: notes.append(f"motivation: {m.home_team} (Title Race)")
                if f.get("away_pts_gap_top", 99) < 3: notes.append(f"motivation: {m.away_team} (Title Race)")
                if f.get("home_pts_gap_bott", 99) < 3: notes.append(f"motivation: {m.home_team} (Relegation Battle)")
                if f.get("away_pts_gap_bott", 99) < 3: notes.append(f"motivation: {m.away_team} (Relegation Battle)")
            
                # Tournament context notes
                if ex.features.get("is_knockout", 0) > 0.5: notes.append("🏆 Knockout Stage")
                if ex.features.get("neutral_venue", 0) > 0.5: notes.append("🏟️ Neutral Venue")
                if ex.features.get("tournament_importance", 1.0) > 1.2: notes.append("🔥 High Importance Match")
                if ex.features.get("is_world_cup", 0) > 0.5: notes.append("🌍 World Cup Match")
        
            if notes: print(f"Notes: {' | '.join(notes)}")
            print("-" * 80)
            shown += 1
        if with_lower:
            print("(Second divisions: the blend did not beat the market out of sample, so no value bets are listed for them.)")

    if have_blender:
        print(f"\nValue bets (blended edge >= {args.min_edge:.0%}, odds <= {args.max_odds:g}"
              f"{', no draws' if args.no_draw_bets else ''})")
        print("=" * 80)
        if not value_bets:
            print("None - the model does not disagree enough with the market on any fixture.")
        for edge, m, label, code, p, avg_odds, odds, book in sorted(value_bets, key=lambda v: -v[0]):
            print(f"  {m.date.strftime('%a %d %b')}  {m.home_team} vs {m.away_team:<18} {label:<9}"
                  f" best {odds:<5.2f} at {book:<14} (avg {avg_odds:<5.2f})  blend {p*100:4.1f}% vs {100/odds:4.1f}%  edge {edge*100:+.1f}%")
        if value_bets and not args.no_log:
            n_new = append_bet_log(args.bet_log, value_bets)
            print(f"Logged {n_new} new bet(s) to {args.bet_log} - run scripts/clv_report.py after the games to check closing-line value.")
        print("Blend = model^w x market^(1-w), w fit out of sample. Out of sample (2025-26 on) the blend beat the bookmaker\n"
              "average on log loss by a small, borderline-significant margin; edges are thin, so take the best price available.")


if __name__ == "__main__":
    main()
