from __future__ import annotations
import csv
import os
import glob
import re
import pandas as pd
from bisect import bisect_left
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from collections import deque
from football_predictor.config import TOP_FIVE_LEAGUES

CLUB_DATA_DIR = "data/club"
INTERNATIONAL_DATA_DIR = "data/international"
WORLD_ELO_DIR = f"{INTERNATIONAL_DATA_DIR}/world_elo"

TEAM_MAPPING = {
    "Paris Saint Germain": "Paris SG", "FC Bayern Munchen": "Bayern Munich",
    "AC Milan": "Milan", "Atletico Madrid": "Ath Madrid",
    "Real Valladolid": "Valladolid", "Borussia M'gladbach": "Gladbach",
    "Manchester United": "Man United", "Tottenham Hotspur": "Tottenham",
    "Manchester City": "Man City", "Leicester City": "Leicester",
    "Wolverhampton Wanderers": "Wolves", "Brighton & Hove Albion": "Brighton",
    "West Ham United": "West Ham", "Newcastle United": "Newcastle",
    "Sheffield United": "Sheffield United", "Norwich City": "Norwich",
    "Bayer Leverkusen": "Leverkusen", "Borussia Dortmund": "Dortmund",
    "Eintracht Frankfurt": "Ein Frankfurt", "Werder Bremen": "Werder Bremen",
    "VfB Stuttgart": "Stuttgart", "FSV Mainz 05": "Mainz",
    "Athletic Club": "Ath Bilbao", "Real Betis": "Betis",
    "Real Sociedad": "Sociedad", "Atletico de Madrid": "Ath Madrid",
    "Sevilla FC": "Sevilla", "Valencia CF": "Valencia",
    "Inter Milan": "Inter", "Internazionale": "Inter",
    "AS Roma": "Roma", "SS Lazio": "Lazio",
    "Hellas Verona": "Verona", "Stade Rennes": "Rennes",
}

WORLD_CUP_TEAM_MAPPING = {
    "USA": "United States",
    "USMNT": "United States",
    "United States of America": "United States",
    "IR Iran": "Iran",
    "Korea Republic": "South Korea",
    "Republic of Korea": "South Korea",
    "Korea DPR": "North Korea",
    "Cote d'Ivoire": "Ivory Coast",
    "Côte d'Ivoire": "Ivory Coast",
    "Türkiye": "Turkey",
    "Czech Republic": "Czechia",
    "Republic of Ireland": "Ireland",
}

# Closing-line features (close_imp_prob_h/a, close_drift_h/a) are deliberately
# NOT model inputs: closing odds are only known at kick-off, so training on
# them leaks information that is unavailable when a bet is placed.
FEATURE_NAMES = [
    "imp_prob_a",
    "imp_prob_d",
    "imp_prob_h",
    "elo_win_prob_a",
    "ema_xg_diff",
    "npxg_diff",
    "elo_draw_prob",
    "market_value_diff",
    "home_market_value",
    "elo_vs_market_h",
    "elo_win_prob_h",
    "match_total_expected",
    "away_concede_rate",
    "form_5_xg_diff",
    "wage_efficiency_diff",
    "attack_defense_diff",
    "h2h_home_win_rate",
    "efficiency_diff",
    "home_xg",
    "away_only_defense_weakness",
    "elo_weighted_xg_diff",
    "home_sot_rate",
    "tactical_trap",
    "away_sot_rate",
    "btts_form",
    "elo_vs_market_a",
    "home_pts_gap_top",
    "elo_xg_gap_a",
    "h2h_recency",
    "home_pts_gap_bott",
    "goal_volatility_diff",
    "intensity_diff",
    "away_pts_gap_bott",
    "home_attack_strength",
    "tilt_clash",
    "home_goal_std",
    "field_tilt",
    "away_defense_weakness",
    "home_att_scaled",
    "ema_xg_ag_diff",
    "def_inj_impact_diff",
    "Combined_SOT",
    "away_def_scaled",
    "elo_diff",
    "h2h_goal_diff",
    "xg_volatility",
    "home_only_xg_strength",
    "away_pts_gap_top",
    "elo_std_diff",
    "home_goal_rate",
    "away_elo_venue",
    "ema_goals_diff",
    "xg_ag_diff",
    "elo_velocity_diff",
    "away_elo_std",
    "draw_propensity_diff",
    "home_concede_rate",
    "elo_venue_diff",
    "low_scoring_bias_diff",
    "away_efficiency",
    "h2h_dominance",
    "ref_home_bias",
    "goal_total_form",
    "home_elo",
    "home_elo_std",
    "away_goal_std",
    "elo_xg_gap_h",
    "home_elo_venue",
    "home_efficiency",
    "home_clean_sheet_rate",
    "away_clean_sheet_rate",
    "momentum_diff",
    "away_goal_rate",
    "chaos_factor",
    "performance_diff",
    "att_inj_impact_diff",
    "npg_diff",
    "away_elo",
    "form_5_ppg_diff",
    "home_ppg_5",
    "league_avg_xg",
    "xg_diff_rolling",
    "ref_card_intensity",
    "away_xg",
    "fatigue_diff",
    "away_ppg_5",
    "ref_strictness_index",
    "top_tier_performance_diff",
    "away_market_value",
    "league_avg_goals",
    "club_elo_diff",
    "form_5_goals_diff",
    "is_injury_tracked",
    "league_id",
]

LEAGUE_ID_MAP = {"E0": 1.0, "D1": 2.0, "SP1": 3.0, "I1": 4.0, "F1": 5.0, "WC": 6.0}
# Prior only now - these used to be applied as-is for every match regardless
# of era (e.g. would still assume pre-2020 home advantage during the
# empty-stadium COVID seasons, when it's well documented home advantage
# collapsed). Real per-match value is computed dynamically below and
# shrunk toward this prior; see _dynamic_home_advantage.
HOME_ADVANTAGE_MAP = {"E0": 75, "D1": 55, "SP1": 60, "I1": 65, "F1": 60, "WC": 75}
_HOME_ADV_SHRINKAGE_K = 30  # pseudo-matches of weight given to the static prior

def _dynamic_home_advantage(league_code: str, home_result_deque) -> float:
    """Blend the static per-league prior with the league's actual recent
    home points-share (1.0 win / 0.5 draw / 0.0 loss, shrunk toward the
    prior when the rolling sample is small), then convert back to Elo-point
    units via the same logistic relationship elo_win_probability uses. Lets
    home advantage track real shifts (e.g. the COVID empty-stadium era)
    instead of assuming a single constant applies across the dataset's
    whole history. Points-share (not pure win-rate) is used as the observed
    signal since it's more data-efficient - draws are informative too, not
    just discarded - and only needs to be comparable in scale to the prior
    for the shrinkage blend to be sensible, not identical in definition."""
    prior_adv = HOME_ADVANTAGE_MAP.get(league_code, 75)
    prior_rate = 1.0 / (1.0 + 10.0 ** (-prior_adv / 400.0))

    results = [x[2] for x in home_result_deque if len(x) > 2]
    n = len(results)
    observed_rate = float(np.mean(results)) if results else prior_rate

    blended_rate = (n * observed_rate + _HOME_ADV_SHRINKAGE_K * prior_rate) / (n + _HOME_ADV_SHRINKAGE_K)
    blended_rate = min(max(blended_rate, 0.05), 0.95)
    return float(400.0 * np.log10(blended_rate / (1.0 - blended_rate)))

TEAM_SLUG_MAP = {
    "fc-arsenal": "Arsenal", "manchester-city": "Man City", "manchester-united": "Man United",
    "fc-liverpool": "Liverpool", "tottenham-hotspur": "Tottenham", "fc-chelsea": "Chelsea",
    "newcastle-united": "Newcastle", "aston-villa": "Aston Villa", "west-ham-united": "West Ham",
    "brighton-hove-albion": "Brighton", "brentford-fc": "Brentford", "fulham-fc": "Fulham",
    "crystal-palace": "Crystal Palace", "everton-fc": "Everton", "nottingham-forest": "Nott'm Forest",
    "wolverhampton-wanderers": "Wolves", "bournemouth-afc": "Bournemouth", "sunderland-afc": "Sunderland",
    "leeds-united": "Leeds", "burnley-fc": "Burnley", "fc-bayern-munchen": "Bayern Munich",
    "borussia-dortmund": "Dortmund", "rb-leipzig": "RB Leipzig", "bayer-04-leverkusen": "Leverkusen",
    "vfb-stuttgart": "Stuttgart", "eintracht-frankfurt": "Ein Frankfurt", "sc-freiburg": "Freiburg",
    "tsg-hoffenheim": "Hoffenheim", "fc-augsburg": "Augsburg", "borussia-monchengladbach": "M'gladbach",
    "werder-bremen": "Werder Bremen", "1-fc-heidenheim-1846": "Heidenheim", "vfl-wolfsburg": "Wolfsburg",
    "1-fc-union-berlin": "Union Berlin", "1-fc-koln": "FC Koln", "hamburger-sv": "Hamburg",
    "mainz-05": "Mainz", "fc-barcelona": "Barcelona", "real-madrid": "Real Madrid",
    "atletico-madrid": "Ath Madrid", "real-sociedad": "Sociedad", "real-betis-balompie": "Betis",
    "villarreal-cf": "Villarreal", "athletic-club": "Ath Bilbao", "valencia-cf": "Valencia",
    "sevilla-fc": "Sevilla", "rcd-mallorca": "Mallorca", "osasuna": "Osasuna",
    "getafe-cf": "Getafe", "las-palmas": "Las Palmas", "rayo-vallecano": "Vallecano",
    "deportivo-alaves": "Alaves", "rc-celta-vigo": "Celta", "fc-internazionale-milano": "Inter",
    "juventus-fc": "Juventus", "ac-milan": "Milan", "ssc-napoli": "Napoli",
    "as-roma": "Roma", "ss-lazio": "Lazio", "atalanta-bc": "Atalanta",
    "acf-fiorentina": "Fiorentina", "torino-fc": "Torino", "bologna-fc-1909": "Bologna",
    "us-lecce": "Lecce", "ac-monza": "Monza", "genoa-cfc": "Genoa",
    "cagliari-calcio": "Cagliari", "hellas-verona": "Verona", "frosinone-calcio": "Frosinone",
    "us-sassuolo": "Sassuolo", "empoli-fc": "Empoli", "venezia-fc": "Venezia",
    "paris-saint-germain": "Paris SG", "olympique-de-marseille": "Marseille", "olympique-lyonnais": "Lyon",
    "rc-lens": "Lens", "lille-osc": "Lille", "stade-rennais-fc": "Rennes",
    "ogc-nice": "Nice", "rc-strasbourg-alsace": "Strasbourg", "fc-nantes": "Nantes",
    "montpellier-hsc": "Montpellier", "stade-brestois-29": "Brest", "toulouse-fc": "Toulouse",
    "le-havre-ac": "Le Havre", "stade-de-reims": "Reims", "fc-lorient": "Lorient",
    "clermont-foot-63": "Clermont", "fc-metz": "Metz",
}

@dataclass
class MatchRow:
    date: datetime
    home_team: str; away_team: str
    home_goals: int; away_goals: int
    result: str
    home_odds: float; draw_odds: float; away_odds: float
    home_sot: int; away_sot: int
    league_code: str = "E0"
    referee: str = "Unknown"
    close_h: float | None = None; close_d: float | None = None; close_a: float | None = None
    home_xg: float | None = None; away_xg: float | None = None
    home_pens: int = 0; away_pens: int = 0
    home_yellows: int = 0; away_yellows: int = 0
    home_reds: int = 0; away_reds: int = 0
    home_fouls: int = 0; away_fouls: int = 0
    tournament: str = ""
    city: str = ""
    country: str = ""
    neutral: bool = False
    group: str = ""
    round_number: int = 0
    has_shootout: int = 0
    # Over/under 2.5 goals prices: bookmaker average and best price (pre-match,
    # not closing). None when the source has no goal-line odds.
    over25_odds: float | None = None; under25_odds: float | None = None
    over25_best: float | None = None; under25_best: float | None = None

@dataclass
class Example:
    match: MatchRow
    features: dict[str, float]
    result_target: str | None = None
    dnb_target: int | None = None # 1=H, 0=A, None=D
    weight: float = 1.0

def canonical_team_name(name: str) -> str:
    normalized = (name or "").strip()
    if not normalized: return normalized
    normalized = TEAM_SLUG_MAP.get(normalized, normalized)
    normalized = TEAM_MAPPING.get(normalized, normalized)
    return WORLD_CUP_TEAM_MAPPING.get(normalized, normalized)

def _parse_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n", ""}:
        return False
    return False

def _parse_int(value, default: int = 0) -> int:
    if value in (None, "", "NaN"):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default

def infer_league_code(row: dict, default_league_code: str = "E0") -> str:
    raw = (row.get("Div") or row.get("Tournament") or row.get("Competition") or row.get("League") or default_league_code)
    raw = str(raw).strip()
    if not raw:
        return default_league_code

    lowered = raw.lower()
    if "world cup" in lowered or lowered in {"wc", "fifa world cup"}:
        return "WC"
    if raw in LEAGUE_ID_MAP:
        return raw
    if default_league_code == "WC":
        return "WC"
    return raw

def infer_tournament_name(row: dict, league_code: str) -> str:
    raw = (
        row.get("tournament")
        or row.get("Tournament")
        or row.get("Competition")
        or row.get("Div")
        or row.get("League")
        or ""
    )
    raw = str(raw).strip()
    if raw:
        return raw
    if league_code == "WC":
        return "FIFA World Cup"
    return ""

def match_tournament_context(match: MatchRow) -> dict[str, float]:
    tournament = (match.tournament or "").strip().lower()
    group_text = (match.group or "").strip().lower()
    round_number = float(match.round_number or 0)

    is_friendly = 1.0 if "friendly" in tournament else 0.0
    is_qualifier = 1.0 if "qualif" in tournament else 0.0
    is_world_cup = 1.0 if "world cup" in tournament or match.league_code == "WC" else 0.0
    is_tournament_match = 1.0 if (is_world_cup or any(k in tournament for k in (
        "cup", "championship", "nations league", "euro", "copa",
        "african", "asian", "gold cup", "olympic", "uefa"
    ))) and not is_friendly else 0.0
    is_group_stage = 1.0 if ("group" in group_text or "group" in tournament) else 0.0
    is_knockout = 1.0 if (
        match.has_shootout
        or any(k in tournament for k in (
            "knockout", "round of 16", "quarter", "semi", "final",
            "third place", "play-off", "playoff"
        ))
    ) else 0.0
    neutral_venue = 1.0 if match.neutral else 0.0

    importance = 1.0
    if is_friendly:
        importance = 0.55
    elif is_qualifier:
        importance = 0.85
    elif is_world_cup:
        importance = 1.35
    elif is_tournament_match:
        importance = 1.10

    if is_knockout:
        importance += 0.20
    if neutral_venue:
        importance += 0.05
    if round_number > 0:
        importance += min(round_number, 10.0) / 100.0

    return {
        "tournament_importance": importance,
        "is_friendly": is_friendly,
        "is_qualifier": is_qualifier,
        "is_tournament_match": is_tournament_match,
        "is_world_cup": is_world_cup,
        "is_knockout": is_knockout,
        "is_group_stage": is_group_stage,
        "neutral_venue": neutral_venue,
        "round_number": round_number,
        "has_shootout": float(match.has_shootout or 0),
    }

def load_club_elo_data() -> dict[str, list[tuple[datetime, datetime, float]]]:
    elo_data = {}
    for path in glob.glob(f"{CLUB_DATA_DIR}/elo/*.csv"):
        team = os.path.basename(path).replace(".csv", "").replace("_", " ")
        try:
            df = pd.read_csv(path)
            df['From'] = pd.to_datetime(df['From'])
            df['To'] = pd.to_datetime(df['To'])
            intervals = []
            for _, r in df.iterrows():
                intervals.append((r['From'], r['To'], float(r['Elo'])))
            elo_data[team] = sorted(intervals)
        except: continue
    return elo_data

def load_world_elo_data() -> dict[int, dict[str, float]]:
    yearly = {}
    for path in glob.glob(f"{WORLD_ELO_DIR}/*.csv"):
        base = os.path.basename(path)
        try:
            year = int(os.path.splitext(base)[0])
        except ValueError:
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        cols = {c.lower(): c for c in df.columns}
        team_col = cols.get("team") or cols.get("country") or cols.get("nation")
        elo_col = cols.get("elo") or cols.get("rating")
        if not team_col or not elo_col:
            continue
        rating_map = {}
        for _, r in df.iterrows():
            team = canonical_team_name(str(r.get(team_col, "")).strip())
            try:
                elo = float(r.get(elo_col))
            except (TypeError, ValueError):
                continue
            if team:
                rating_map[team] = elo
        if rating_map:
            yearly[year] = rating_map
    return yearly

def get_club_elo(team: str, date: datetime, lookup: dict) -> float:
    if team not in lookup: return 1500.0
    for f, t, elo in lookup[team]:
        if f <= date <= t: return elo
    if date > lookup[team][-1][1]: return lookup[team][-1][2]
    return 1500.0

def get_world_elo(team: str, date: datetime, yearly_lookup: dict[int, dict[str, float]]) -> float:
    if not yearly_lookup:
        return 1500.0

    team = canonical_team_name(team)
    target_year = date.year
    if target_year in yearly_lookup and team in yearly_lookup[target_year]:
        return yearly_lookup[target_year][team]

    years = sorted(yearly_lookup)
    if not years:
        return 1500.0

    eligible_years = [y for y in years if y <= target_year]
    if eligible_years:
        for y in reversed(eligible_years):
            if team in yearly_lookup.get(y, {}):
                return yearly_lookup[y][team]

    for y in years:
        if team in yearly_lookup.get(y, {}):
            return yearly_lookup[y][team]

    return 1500.0

def load_team_market_values() -> dict[str, float]:
    path = f"{CLUB_DATA_DIR}/team_market_values.csv"
    if not os.path.exists(path): return {}
    df = pd.read_csv(path)
    return dict(zip(df['Team'], df['Market_Value_M']))

def load_team_wages() -> dict[str, float]:
    path = f"{CLUB_DATA_DIR}/team_wages.csv"
    if not os.path.exists(path): return {}
    df = pd.read_csv(path)
    # Take the most recent season per team, not an average across seasons -
    # averaging silently dilutes current squad cost with stale prior-season
    # data (this was a no-op bug while only one season existed; it stopped
    # being a no-op once multi-season data was added). "Season" strings sort
    # correctly as-is (e.g. "2025-26" > "2024-25").
    if 'Season' in df.columns:
        df = df.sort_values('Season').drop_duplicates(subset='Team', keep='last')
    return dict(zip(df['Team'], df['Weekly_Wage_EUR']))

def rest_snapshot(team: str, match_date: datetime, calendar: dict[str, list[datetime]]) -> dict[str, float]:
    dates = calendar.get(team, [])
    if not dates: return {"rest_days_all": 10.0, "short_rest": 0.0, "congestion_score": 0.0, "rustiness": 0.0}
    idx = bisect_left(dates, match_date)
    prev = dates[:idx]
    if not prev: return {"rest_days_all": 10.0, "short_rest": 0.0, "congestion_score": 0.0, "rustiness": 0.0}
    days = (match_date - prev[-1]).days
    m10 = sum(1 for d in prev if 0 < (match_date - d).days <= 10)
    return {
        "rest_days_all": float(min(max(days, 2), 20)),
        "short_rest": 1.0 if days <= 3 else 0.0,
        "congestion_score": 1.0 if m10 >= 3 else 0.0,
        "rustiness": 1.0 if days >= 12 else 0.0
    }

@dataclass
class TeamHistory:
    elo: float = 1500.0; matches: int = 0
    weekly_wage: float = 0.0
    elo_history: deque[float] = field(default_factory=lambda: deque(maxlen=6))
    xg: deque[float] = field(default_factory=lambda: deque(maxlen=15))
    npxg: deque[float] = field(default_factory=lambda: deque(maxlen=15))
    xg_ag: deque[float] = field(default_factory=lambda: deque(maxlen=15))
    xg_5: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    xg_ag_5: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    h_only_xg: deque[float] = field(default_factory=lambda: deque(maxlen=8))
    a_only_xg_conc: deque[float] = field(default_factory=lambda: deque(maxlen=8))
    goals_for: deque[int] = field(default_factory=lambda: deque(maxlen=10))
    npg_for: deque[int] = field(default_factory=lambda: deque(maxlen=10))
    goals_5: deque[int] = field(default_factory=lambda: deque(maxlen=5))
    goals_against: deque[int] = field(default_factory=lambda: deque(maxlen=10))
    sot_for: deque[int] = field(default_factory=lambda: deque(maxlen=10))
    clean_sheets: deque[int] = field(default_factory=lambda: deque(maxlen=10))
    draws: deque[int] = field(default_factory=lambda: deque(maxlen=15))
    under_25: deque[int] = field(default_factory=lambda: deque(maxlen=15))
    points_5: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    top_tier_results: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    last_match_date: datetime | None = None
    
    league_points: int = 0; league_gd: int = 0; current_season: str = ""
    ema_xg: float = 1.2; ema_xg_ag: float = 1.2; ema_goals: float = 1.2; ema_alpha: float = 0.25
    
    # Territorial & Intensity Metrics (Elite Overhaul)
    deep_for: deque[int] = field(default_factory=lambda: deque(maxlen=15))
    deep_ag: deque[int] = field(default_factory=lambda: deque(maxlen=15))
    ppda: deque[float] = field(default_factory=lambda: deque(maxlen=15))
    ss_ratings: deque[float] = field(default_factory=lambda: deque(maxlen=10))

    # Venue-specific Elo deltas
    elo_h_delta: float = 0.0
    elo_a_delta: float = 0.0

    def snapshot(self, match_date, leader_pts=0, bottom_pts=0):
        avg_xg = np.mean(self.xg) if self.xg else 1.2
        goal_list = list(self.goals_for); sot_list = list(self.sot_for)
        goal_rate = float(np.mean(goal_list)) if goal_list else 1.2
        sot_rate = float(np.mean(sot_list)) if sot_list else 4.0
        
        return {
            "elo": self.elo, "elo_h": self.elo + self.elo_h_delta, "elo_a": self.elo + self.elo_a_delta,
            "momentum": np.mean(list(self.xg)[-3:]) - avg_xg if len(self.xg) >= 3 else 0,
            "top_perf": np.mean(self.top_tier_results) if self.top_tier_results else 0.5,
            "ppg_5": float(np.mean(self.points_5)) if self.points_5 else 1.3,
            "goals_5": float(np.mean(self.goals_5)) if self.goals_5 else 1.2,
            "xg_5": np.mean(self.xg_5) if self.xg_5 else avg_xg,
            "xg_ag_5": np.mean(self.xg_ag_5) if self.xg_ag_5 else 1.2,
            "xg": avg_xg, "npxg": np.mean(self.npxg) if self.npxg else avg_xg,
            "xg_ag": np.mean(self.xg_ag) if self.xg_ag else 1.2,
            "h_only": np.mean(self.h_only_xg) if self.h_only_xg else avg_xg,
            "a_only": np.mean(self.a_only_xg_conc) if self.a_only_xg_conc else 1.2,
            "fatigue": min(max((match_date - self.last_match_date).days, 2), 14) if self.last_match_date else 10,
            "velocity": (self.elo - self.elo_history[0]) if len(self.elo_history) > 1 else 0.0,
            "goal_rate": goal_rate, "npg_rate": float(np.mean(list(self.npg_for))) if self.npg_for else 1.1,
            "concede_rate": float(np.mean(self.goals_against)) if self.goals_against else 1.2,
            "clean_sheet_rate": float(np.mean(self.clean_sheets)) if self.clean_sheets else 0.25,
            "draw_rate": float(np.mean(self.draws)) if self.draws else 0.28,
            "under_25_rate": float(np.mean(self.under_25)) if self.under_25 else 0.5,
            "sot_rate": sot_rate, "efficiency": goal_rate / max(sot_rate, 0.5),
            "goal_std": float(np.std(goal_list)) if len(goal_list) > 2 else 0.5,
            "ema_xg": self.ema_xg, "ema_xg_ag": self.ema_xg_ag, "ema_goals": self.ema_goals,
            "field_tilt": np.mean(self.deep_for) / max(np.mean(self.deep_for) + np.mean(self.deep_ag), 1.0) if len(self.deep_for) > 0 else 0.5,
            "intensity": np.mean(self.ppda) if len(self.ppda) > 0 else 12.0,
            "performance_quality": np.mean(self.ss_ratings) if len(self.ss_ratings) > 0 else 6.7,
            "wage_efficiency": (self.elo / self.weekly_wage) * 1000 if self.weekly_wage > 0 else 1.0,
            "pts": self.league_points, "pts_gap_top": max(0, leader_pts - self.league_points),
            "pts_gap_bott": max(0, self.league_points - bottom_pts),
            "elo_std": float(np.std(list(self.elo_history))) if len(self.elo_history) > 1 else 0.0,
        }

    def update(self, g_for, g_ag, opp_elo, xg_for, xg_ag, sot_for, sot_against, is_home, match_date, is_opp_top_tier, pens_for=0, season="", deep_for=5, deep_ag=5, ppda=12.0, ss_rating=6.7):
        if self.current_season != season:
            self.league_points = 0; self.league_gd = 0; self.current_season = season
            
        pts = 3.0 if g_for > g_ag else (1.0 if g_for == g_ag else 0.0)
        self.league_points += int(pts); self.league_gd += (g_for - g_ag)
        
        # Dynamic K-factor
        days_inactive = (match_date - self.last_match_date).days if self.last_match_date else 30
        if self.matches < 20 or days_inactive > 30: k = 40
        elif self.elo > 2400: k = 16
        else: k = 32

        actual = 1.0 if g_for > g_ag else (0.5 if g_for == g_ag else 0.0)
        expected = 1 / (1 + 10 ** ((opp_elo - self.elo) / 400))
        change = k * (actual - expected)
        
        self.elo_history.append(self.elo); self.elo += change
        if is_home: self.elo_h_delta += change
        else: self.elo_a_delta += change
        
        self.matches += 1; self.xg.append(xg_for); self.xg_ag.append(xg_ag); self.xg_5.append(xg_for); self.xg_ag_5.append(xg_ag); self.last_match_date = match_date
        self.deep_for.append(int(deep_for)); self.deep_ag.append(int(deep_ag)); self.ppda.append(float(ppda)); self.ss_ratings.append(float(ss_rating))
        
        npg = max(0, g_for - pens_for); npxg = max(0.1, xg_for - (pens_for * 0.79))
        self.npg_for.append(npg); self.npxg.append(npxg)
        self.goals_for.append(g_for); self.goals_5.append(g_for); self.goals_against.append(g_ag); self.sot_for.append(sot_for)
        self.points_5.append(pts); self.clean_sheets.append(1 if g_ag == 0 else 0); self.draws.append(1 if g_for == g_ag else 0)
        self.under_25.append(1 if (g_for + g_ag) < 2.5 else 0)
        self.ema_xg = (xg_for * self.ema_alpha) + (self.ema_xg * (1 - self.ema_alpha))
        self.ema_xg_ag = (xg_ag * self.ema_alpha) + (self.ema_xg_ag * (1 - self.ema_alpha))
        self.ema_goals = (g_for * self.ema_alpha) + (self.ema_goals * (1 - self.ema_alpha))
        if is_opp_top_tier: self.top_tier_results.append(actual)
        if is_home: self.h_only_xg.append(xg_for)
        else: self.a_only_xg_conc.append(xg_for)

@dataclass
class RefereeHistory:
    matches: int = 0
    home_wins: int = 0
    total_goals: int = 0
    yellow_cards: int = 0
    red_cards: int = 0
    fouls: int = 0
    
    def snapshot(self, league_avg_h_win=0.44):
        if self.matches < 5: return {"h_win_bias": 1.0, "strictness": 0.5, "card_intensity": 0.5}
        h_win_rate = self.home_wins / self.matches
        avg_goals = self.total_goals / self.matches
        avg_cards = (self.yellow_cards + self.red_cards * 2) / self.matches
        
        return {
            "h_win_bias": h_win_rate / league_avg_h_win,
            "strictness": 1.0 if avg_goals > 3.0 else 0.5,
            "card_intensity": avg_cards / 5.0
        }
    
    def update(self, result, goals, hy, ay, hr, ar, hf, af):
        self.matches += 1
        if result == 'H': self.home_wins += 1
        self.total_goals += goals
        self.yellow_cards += (hy + ay)
        self.red_cards += (hr + ar)
        self.fouls += (hf + af)

def load_injury_impact(path: str | None = None) -> dict[str, list[tuple[datetime, datetime, float, str, str]]]:
    injury_lookup = {}
    absence_files = glob.glob(f"{CLUB_DATA_DIR}/tm_absences_*.csv")
    if not absence_files and path and os.path.exists(path): absence_files = [path]
    if not absence_files: return {}
    for p in absence_files:
        if not os.path.exists(p): continue
        with open(p, "r", encoding="utf-8-sig") as h:
            for r in csv.DictReader(h):
                t = canonical_team_name(r.get("team", ""))
                def parse_dt(v):
                    for f in ("%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y"):
                        try: return datetime.strptime(v, f)
                        except: continue
                    return None
                start = parse_dt(r.get("absence_start") or r.get("start") or "")
                if t and start:
                    end = parse_dt(r.get("absence_end") or r.get("end") or "") or datetime.max
                    rating = float(r.get("importance_score") or r.get("impact_rating") or 0)
                    relevance = r.get("relevance", "both")
                    injury_lookup.setdefault(t, []).append((start, end, rating, r.get("player", "Unknown"), relevance))
    return injury_lookup

def load_player_impact_deltas(path: str | None = None) -> dict[str, float]:
    imap = {}
    for path in glob.glob(f"{CLUB_DATA_DIR}/tm_impact_*.csv"):
        with open(path, "r", encoding="utf-8-sig") as h:
            for r in csv.DictReader(h):
                t = canonical_team_name(r.get("team", ""))
                if t: imap[t] = float(r.get("impact_on_ppg", 0))
    return imap

def get_active_impact_score(team: str, date: datetime, inj_map: dict, imp_map: dict) -> tuple[float, float, float]:
    att_inj = sum(rating for (s, e, rating, _, rel) in inj_map.get(team, []) if s <= date <= e and rel in ("attack", "both"))
    def_inj = sum(rating for (s, e, rating, _, rel) in inj_map.get(team, []) if s <= date <= e and rel in ("defense", "both"))
    return att_inj, def_inj, imp_map.get(team, 0.0)

def normalized_implied_probabilities(h, d, a) -> dict[str, float]:
    p_h, p_d, p_a = 1/max(h, 1.01), 1/max(d, 1.01), 1/max(a, 1.01)
    s = p_h + p_d + p_a
    return {"H": p_h/s, "D": p_d/s, "A": p_a/s}

def elo_win_probability(home_elo: float, away_elo: float, home_advantage: float = 75.0) -> dict[str, float]:
    """
    Convert Elo ratings into win/draw/loss probabilities using the standard
    Elo formula. Draw probability is estimated from match closeness — it peaks
    at ~28% when teams are evenly matched and shrinks as the Elo gap widens.
    This is more informative than raw elo_diff because the relationship between
    Elo gap and win probability is non-linear; XGBoost would have to learn this
    curve itself, whereas this function does the conversion upfront.
    """
    adjusted_home = home_elo + home_advantage
    diff = adjusted_home - away_elo
    p_home = 1.0 / (1.0 + 10.0 ** (-diff / 400.0))
    p_away = 1.0 / (1.0 + 10.0 ** (diff / 400.0))
    closeness = max(0.0, 1.0 - abs(p_home - 0.5) * 2.0)
    p_draw = 0.28 * closeness
    total = p_home + p_away + p_draw
    return {"h": p_home / total, "d": p_draw / total, "a": p_away / total}

def compute_h2h_features(home_team: str, away_team: str, h2h_history: dict, match_date: datetime) -> dict[str, float]:
    """
    Compute richer head-to-head features from the full H2H history dict.
    Rather than just the mean result (which loses information about goal
    differences and recency), we compute:
      - h2h_home_win_rate: fraction of last 6 meetings won by today's home team
      - h2h_goal_diff: average goal difference for the home team across those meetings
      - h2h_recency: how many days since the last H2H meeting (capped at 365)
    These three numbers together tell the model whether this is a historical
    rivalry with a dominant side, and whether that history is recent or stale.
    """
    pair = tuple(sorted([home_team, away_team]))
    # Convert deque to list immediately so all slice operations work correctly
    records = list(h2h_history.get(pair, {}).get("records", []))
    if not records:
        return {"h2h_home_win_rate": 0.5, "h2h_goal_diff": 0.0, "h2h_recency": 365.0}

    home_is_first = home_team == pair[0]
    wins, goal_diffs, last_date = 0, [], None

    for rec in records[-6:]:
        date, gd = rec["date"], rec["gd"]  # gd is from pair[0]'s perspective
        if not home_is_first:
            gd = -gd
        wins += 1 if gd > 0 else 0
        goal_diffs.append(gd)
        if last_date is None or date > last_date:
            last_date = date

    n = len(records[-6:])
    win_rate = wins / n if n > 0 else 0.5
    avg_gd = float(np.mean(goal_diffs)) if goal_diffs else 0.0
    recency = float(min((match_date - last_date).days, 365)) if last_date else 365.0

    return {"h2h_home_win_rate": win_rate, "h2h_goal_diff": avg_gd, "h2h_recency": recency}

# Second divisions can be loaded to give promoted teams a pre-promotion
# history (Elo, form). Off by default: out of sample (2025-26 onwards) it did
# not improve 1X2 log loss (0.9741 with vs 0.9739 without), most likely
# because second-division Elo is on its own scale and overrates promoted
# sides. Training and evaluation always stay on the top five leagues.
TOP5_CODES = ("E0", "SP1", "D1", "I1", "F1")
LOWER_DIVISION_CODES = ("E1", "SP2", "D2", "I2", "F2")

def league_result_files(include_lower: bool = False) -> list[str]:
    import glob
    files = glob.glob(f"{CLUB_DATA_DIR}/top5/**/*.csv", recursive=True)
    if include_lower:
        files += glob.glob(f"{CLUB_DATA_DIR}/lower/**/*.csv", recursive=True)
    return sorted(files)

# Goals per shot on target, fitted on ~29k top-5 team-matches (2014-2026,
# football-data.co.uk). Off-target shots added ~nothing (coef -0.02).
_SOT_XG_PER_SHOT = 0.34

def _open_csv_text(path: str):
    """football-data.co.uk files before ~2021 are Latin-1, newer ones UTF-8."""
    import io
    raw = open(path, "rb").read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return io.StringIO(text)

# ---------------------------------------------------------------------------
# Understat xG (2017/18-2025/26 top five), from the archive at xgtables.io
# (scripts/download_understat_xg.py). Figures are Understat's.
# ---------------------------------------------------------------------------
UNDERSTAT_XG_DIR = f"{CLUB_DATA_DIR}/xg/understat"
_UNDERSTAT_NAMES = {  # Understat spelling -> football-data.co.uk spelling
    "Arminia Bielefeld": "Bielefeld", "Borussia M.Gladbach": "M'gladbach", "Celta Vigo": "Celta",
    "Clermont Foot": "Clermont", "Deportivo La Coruna": "La Coruna", "Espanyol": "Espanol",
    "FC Cologne": "FC Koln", "FC Heidenheim": "Heidenheim", "Fortuna Duesseldorf": "Fortuna Dusseldorf",
    "Greuther Fuerth": "Greuther Furth", "Hamburger SV": "Hamburg", "Hannover 96": "Hannover",
    "Hertha Berlin": "Hertha", "Mainz 05": "Mainz", "Nottingham Forest": "Nott'm Forest",
    "Nuernberg": "Nurnberg", "Parma Calcio 1913": "Parma", "RasenBallsport Leipzig": "RB Leipzig",
    "Rayo Vallecano": "Vallecano", "Real Oviedo": "Oviedo", "SD Huesca": "Huesca", "SPAL 2013": "Spal",
    "Saint-Etienne": "St Etienne", "St. Pauli": "St Pauli", "West Bromwich Albion": "West Brom",
}
_understat_cache: dict | None = None

def understat_xg_lookup() -> dict:
    """(date, home, away) -> (home_xg, away_xg). Opt-in: empty unless
    FP_USE_UNDERSTAT=1. Out of sample (Dec 2026) real Understat xG did not beat
    the shots-on-target proxy (1X2 log loss 0.9768 vs 0.9763 on 2025/26, blend
    0.9757 vs 0.9751), and the archive stops at 2025/26, so the proxy stays the
    default."""
    global _understat_cache
    if os.environ.get("FP_USE_UNDERSTAT") != "1":
        return {}
    if _understat_cache is None:
        import glob
        _understat_cache = {}
        for path in glob.glob(f"{UNDERSTAT_XG_DIR}/*/*.csv"):
            with open(path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r.get("totals_unreliable") == "true" or not r.get("home_xg"):
                        continue
                    try:
                        d = datetime.strptime(r["date"], "%Y-%m-%d").date()
                        h = canonical_team_name(_UNDERSTAT_NAMES.get(r["home"], r["home"]))
                        a = canonical_team_name(_UNDERSTAT_NAMES.get(r["away"], r["away"]))
                        _understat_cache[(d, h, a)] = (float(r["home_xg"]), float(r["away_xg"]))
                    except (KeyError, ValueError):
                        continue
    return _understat_cache

def _understat_xg_for(lookup: dict, date: datetime, home: str, away: str):
    from datetime import timedelta
    d = date.date()
    for delta in (0, -1, 1):  # kick-off dates can differ by a day across time zones
        hit = lookup.get((d + timedelta(days=delta), home, away))
        if hit:
            return hit
    return None

def load_dataset(path: str, default_league_code: str = "E0") -> list[MatchRow]:
    matches = []
    if not os.path.exists(path): return []
    with _open_csv_text(path) as f:
        for r in csv.DictReader(f):
            try:
                def parse_date(value: str) -> datetime:
                    for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
                        try:
                            return datetime.strptime(value, fmt)
                        except Exception:
                            continue
                    return datetime.fromisoformat(value)

                date_value = r.get("Date") or r.get("date") or ""
                hg_raw = r.get("FTHG") or r.get("home_score") or r.get("HomeScore") or r.get("home_goals")
                ag_raw = r.get("FTAG") or r.get("away_score") or r.get("AwayScore") or r.get("away_goals")
                hg = int(float(hg_raw)) if hg_raw not in (None, "", "NaN") else 0
                ag = int(float(ag_raw)) if ag_raw not in (None, "", "NaN") else 0
                oh_raw = r.get("AvgH") or r.get("B365H") or r.get("Home Odds") or r.get("home_odds")
                od_raw = r.get("AvgD") or r.get("B365D") or r.get("Draw Odds") or r.get("draw_odds")
                oa_raw = r.get("AvgA") or r.get("B365A") or r.get("Away Odds") or r.get("away_odds")
                oh = float(oh_raw) if oh_raw not in (None, "", "NaN") else 2.0
                od = float(od_raw) if od_raw not in (None, "", "NaN") else 3.0
                oa = float(oa_raw) if oa_raw not in (None, "", "NaN") else 3.0
                ch_raw = r.get("AvgCH") or r.get("B365CH") or oh_raw or oh
                cd_raw = r.get("AvgCD") or r.get("B365CD") or od_raw or od
                ca_raw = r.get("AvgCA") or r.get("B365CA") or oa_raw or oa
                ch = float(ch_raw) if ch_raw not in (None, "", "NaN") else oh
                cd = float(cd_raw) if cd_raw not in (None, "", "NaN") else od
                ca = float(ca_raw) if ca_raw not in (None, "", "NaN") else oa
                h_xg_raw = r.get("Home_xG")
                a_xg_raw = r.get("Away_xG")
                h_xg = float(h_xg_raw) if h_xg_raw not in (None, "", "0", "0.0") else None
                a_xg = float(a_xg_raw) if a_xg_raw not in (None, "", "0", "0.0") else None
                # No sourced xG: fall back to a shots-on-target proxy so the
                # rolling xG features carry signal instead of a constant 1.2.
                # Used only to update team history after the match (never as
                # a pre-match input for the match itself).
                if h_xg is None and r.get("HST") not in (None, ""):
                    h_xg = _SOT_XG_PER_SHOT * float(r["HST"])
                if a_xg is None and r.get("AST") not in (None, ""):
                    a_xg = _SOT_XG_PER_SHOT * float(r["AST"])
                def _odds(*cols):
                    for c in cols:
                        v = r.get(c)
                        if v not in (None, "", "NaN"):
                            try:
                                return float(v) if float(v) > 1.0 else None
                            except ValueError:
                                continue
                    return None
                # Newer files: Avg/Max; before 2019/20: BbAv/BbMx (Betbrain).
                o25 = _odds("Avg>2.5", "BbAv>2.5", "B365>2.5", "P>2.5")
                u25 = _odds("Avg<2.5", "BbAv<2.5", "B365<2.5", "P<2.5")
                o25_best = _odds("Max>2.5", "BbMx>2.5") or o25
                u25_best = _odds("Max<2.5", "BbMx<2.5") or u25
                home_team_raw = r.get("HomeTeam") or r.get("Home Team") or r.get("home_team") or r.get("home team")
                away_team_raw = r.get("AwayTeam") or r.get("Away Team") or r.get("away_team") or r.get("away team")
                if not home_team_raw or not away_team_raw:
                    continue
                result = None
                if r.get("FTR") in ("H", "D", "A"):
                    result = r.get("FTR")
                elif hg_raw not in (None, "", "NaN") and ag_raw not in (None, "", "NaN"):
                    result = "H" if hg > ag else "A" if ag > hg else "D"
                matches.append(MatchRow(
                    date=parse_date(date_value),
                    home_team=canonical_team_name(home_team_raw),
                    away_team=canonical_team_name(away_team_raw),
                    home_goals=hg, away_goals=ag, result=result or "",
                    home_odds=oh, draw_odds=od, away_odds=oa, close_h=ch, close_d=cd, close_a=ca,
                    home_sot=int(float(r.get("HST") or r.get("Home_SOT") or 0)), away_sot=int(float(r.get("AST") or r.get("Away_SOT") or 0)),
                    league_code=infer_league_code(r, default_league_code), referee=r.get("Referee") or "Unknown",
                    home_xg=h_xg, away_xg=a_xg,
                    home_pens=int(float(r.get("Home_Pen_Goals") or 0)),
                    away_pens=int(float(r.get("Away_Pen_Goals") or 0)),
                    home_yellows=int(r.get("HY") or 0),
                    away_yellows=int(r.get("AY") or 0),
                    home_reds=int(r.get("HR") or 0),
                    away_reds=int(r.get("AR") or 0),
                    home_fouls=int(r.get("HF") or 10),
                    away_fouls=int(r.get("AF") or 10),
                    tournament=infer_tournament_name(r, infer_league_code(r, default_league_code)),
                    city=str(r.get("city") or ""),
                    country=str(r.get("country") or ""),
                    neutral=_parse_bool(r.get("neutral")),
                    group=str(r.get("group") or r.get("Group") or ""),
                    round_number=_parse_int(r.get("round_number") or r.get("Round Number")),
                    has_shootout=1 if _parse_bool(r.get("shootout")) else 0,
                    over25_odds=o25, under25_odds=u25, over25_best=o25_best, under25_best=u25_best,
                ))
            except: continue
    # Real Understat xG replaces the shots-on-target proxy where available.
    # Like the proxy, it only updates team history after the match.
    lookup = understat_xg_lookup()
    if lookup:
        for m in matches:
            hit = _understat_xg_for(lookup, m.date, m.home_team, m.away_team)
            if hit:
                m.home_xg, m.away_xg = hit
    return matches

_COMP_TO_LEAGUE_CODE = {name: code for code, name in TOP_FIVE_LEAGUES.items()}

def load_fbref_matches(path: str) -> list[MatchRow]:
    import pandas as pd
    import glob
    historical_odds = {}
    league_files = glob.glob(f"{CLUB_DATA_DIR}/top5/**/*.csv", recursive=True)
    for f_path in league_files:
        try:
            df = pd.read_csv(f_path)
            for _, r in df.iterrows():
                dt = datetime.strptime(r["Date"], "%d/%m/%Y") if "/" in r["Date"] else datetime.strptime(r["Date"], "%Y-%m-%d")
                ht = canonical_team_name(r["HomeTeam"])
                oh, od, oa = float(r.get("AvgH") or r.get("B365H") or 3.0), float(r.get("AvgD") or r.get("B365D") or 3.0), float(r.get("AvgA") or r.get("B365A") or 3.0)
                ch, cd, ca = float(r.get("AvgCH") or r.get("B365CH") or oh), float(r.get("AvgCD") or r.get("B365CD") or od), float(r.get("AvgCA") or r.get("B365CA") or oa)
                historical_odds[f"{dt.strftime('%Y-%m-%d')}_{ht}"] = {"oh": oh, "od": od, "oa": oa, "ch": ch, "cd": cd, "ca": ca}
        except: continue
    df = pd.read_csv(path)
    matches = []
    # FBref match logs carry one row per team per match (home team's row has
    # venue='Home', away team's row has venue='Away' for the *same* match).
    # Without this filter, every match was built twice - once correctly and
    # once with home/away reversed (the away team's own row was still read
    # as if `team` were the home side), doubling the dataset with corrupted
    # mirror-image fixtures.
    home_rows = df[df['venue'] == 'Home']
    for _, r in home_rows.iterrows():
        try:
            date_val = datetime.strptime(r['date'], "%Y-%m-%d")
            home_team = canonical_team_name(r['team'])
            away_team = canonical_team_name(r['opponent'])
            hg, ag = int(r['gf']), int(r['ga'])
            away_row = df[(df['date'] == r['date']) & (df['team'] == r['opponent'])]
            away_sot = int(away_row.iloc[0]['sot']) if not away_row.empty else 0
            home_sot = int(r['sot'])
            odds_key = f"{date_val.strftime('%Y-%m-%d')}_{home_team}"
            odds = historical_odds.get(odds_key, {"oh": 3.0, "od": 3.0, "oa": 3.0, "ch": 3.0, "cd": 3.0, "ca": 3.0})
            # `league` is missing for some rows (e.g. all Bundesliga rows);
            # `comp` is the complete column - always prefer it.
            league_code = _COMP_TO_LEAGUE_CODE.get(r.get('comp'), "E0")
            matches.append(MatchRow(
                date=date_val, home_team=home_team, away_team=away_team,
                home_goals=hg, away_goals=ag, result="H" if hg > ag else "A" if ag > hg else "D",
                home_odds=odds["oh"], draw_odds=odds["od"], away_odds=odds["oa"],
                close_h=odds["ch"], close_d=odds["cd"], close_a=odds["ca"],
                home_sot=home_sot, away_sot=away_sot,
                league_code=league_code, referee="Unknown",
                home_pens=int(r.get('pk', 0)), away_pens=0
            ))
        except: continue
    return matches

def build_examples(matches: list[MatchRow], xg_data: dict = None, ss_ratings: dict = None, injury_data: dict = None, impact_data: dict = None, all_comp_calendar: dict[str, list[datetime]] | None = None):
    histories, examples, h2h_history, league_stats, ref_stats = {}, [], {}, {}, {}
    xg_map = xg_data or {}; ss_map = ss_ratings or {}; inj_map = injury_data or {}; imp_map = impact_data or {}; rest_calendar = all_comp_calendar or {}
    
    club_elo_map = load_club_elo_data()
    world_elo_map = load_world_elo_data()
    team_values = load_team_market_values()
    team_wages = load_team_wages()
    
    matches.sort(key=lambda m: m.date)
    
    for m in matches:
        season = f"{m.date.year}_WC" if m.league_code == "WC" else f"{m.date.year if m.date.month < 8 else m.date.year+1}_{m.league_code}"
        h_h, a_h = histories.setdefault(m.home_team, TeamHistory()), histories.setdefault(m.away_team, TeamHistory())
        r_h = ref_stats.setdefault(m.referee, RefereeHistory())
        
        # Inject wage into history
        if m.league_code == "WC":
            h_h.weekly_wage = 0.0
            a_h.weekly_wage = 0.0
        else:
            h_h.weekly_wage = team_wages.get(m.home_team, 500000.0)
            a_h.weekly_wage = team_wages.get(m.away_team, 500000.0)

        league_teams = [h for h in histories.values() if h.current_season == season]
        league_pts = [h.league_points for h in league_teams]
        leader_pts = max(league_pts) if league_pts else 0
        bottom_pts = min(league_pts) if league_pts else 0
        
        h_s, a_s = h_h.snapshot(m.date, leader_pts, bottom_pts), a_h.snapshot(m.date, leader_pts, bottom_pts)
        r_s = r_h.snapshot()
        
        if m.league_code == "WC":
            p_elo_h = get_world_elo(m.home_team, m.date, world_elo_map)
            p_elo_a = get_world_elo(m.away_team, m.date, world_elo_map)
        else:
            p_elo_h = get_club_elo(m.home_team, m.date, club_elo_map)
            p_elo_a = get_club_elo(m.away_team, m.date, club_elo_map)
        if p_elo_h: h_s["elo"] = p_elo_h
        if p_elo_a: a_s["elo"] = p_elo_a

        h_rest, a_rest = rest_snapshot(m.home_team, m.date, rest_calendar), rest_snapshot(m.away_team, m.date, rest_calendar)
        l_deque = league_stats.setdefault(m.league_code, deque(maxlen=50))

        # Refined Home Advantage: Respect 'neutral' flag; dynamic per-league
        # estimate (shrunk toward the static prior) instead of a flat
        # constant applied across the dataset's whole history regardless
        # of era.
        base_adv = _dynamic_home_advantage(m.league_code, l_deque)
        home_adv = 0 if m.neutral else base_adv

        avg_l_goals, avg_l_xg = np.mean([x[0] for x in l_deque]) if l_deque else 2.7, np.mean([x[1] for x in l_deque]) if l_deque else 2.5
        
        h_att_inj, h_def_inj, h_imp_val = get_active_impact_score(m.home_team, m.date, inj_map, imp_map)
        a_att_inj, a_def_inj, a_imp_val = get_active_impact_score(m.away_team, m.date, inj_map, imp_map)
        
        if h_h.matches >= 5 and a_h.matches >= 5:
            pair = tuple(sorted([m.home_team, m.away_team]))
            h2h_val = np.mean(h2h_history.get(pair, {}).get("simple", [0.0]) or [0.0])
            if m.home_team != pair[0]: h2h_val *= -1
            h_attack = (0.7 * h_s["xg"] + 0.3 * h_s["goals_5"]) - (h_att_inj / 100.0)
            a_defense = (0.7 * a_s["concede_rate"] + 0.3 * a_s["a_only"]) + (a_def_inj / 100.0)
            
            if m.league_code == "WC":
                h_mv, a_mv = 0.0, 0.0
            else:
                h_mv, a_mv = team_values.get(m.home_team, 100.0), team_values.get(m.away_team, 100.0)
            
            feats = {
                "league_id": LEAGUE_ID_MAP.get(m.league_code, 1.0), "league_avg_goals": avg_l_goals, "league_avg_xg": avg_l_xg,
                "club_elo_diff": h_s["elo"] - a_s["elo"],
                "home_elo": h_s["elo"], "away_elo": a_s["elo"], "elo_diff": (h_s["elo"] + home_adv) - a_s["elo"],
                "home_elo_venue": h_s["elo_h"], "away_elo_venue": a_s["elo_a"], "elo_venue_diff": h_s["elo_h"] - a_s["elo_a"],
                "home_xg": h_s["xg"], "away_xg": a_s["xg"], "xg_diff_rolling": h_s["xg"] - a_s["xg"],
                "home_ppg_5": h_s["ppg_5"], "away_ppg_5": a_s["ppg_5"], "form_5_ppg_diff": h_s["ppg_5"] - a_s["ppg_5"],
                "momentum_diff": h_s["momentum"], "top_tier_performance_diff": h_s["top_perf"] - a_s["top_perf"],
                "form_5_goals_diff": h_s["goals_5"] - a_s["goals_5"], "form_5_xg_diff": h_s["xg_5"] - a_s["xg_5"],
                "att_inj_impact_diff": h_att_inj - a_att_inj, "def_inj_impact_diff": h_def_inj - a_def_inj,
                "player_impact_ppg_diff": h_imp_val - a_imp_val, "is_injury_tracked": 1 if (m.home_team in inj_map or m.away_team in inj_map) else 0,
                "fatigue_diff": h_s["fatigue"] - a_s["fatigue"], "congestion_diff": h_rest["congestion_score"] - a_rest["congestion_score"],
                "h2h_dominance": h2h_val, "elo_velocity_diff": h_s["velocity"] - a_s["velocity"],
                "draw_propensity_diff": h_s["draw_rate"] - a_s["draw_rate"], "low_scoring_bias_diff": h_s["under_25_rate"] - a_s["under_25_rate"],
                "home_only_xg_strength": h_s["h_only"], "away_only_defense_weakness": a_s["a_only"],
                "home_attack_strength": h_attack, "away_defense_weakness": a_defense,
                "attack_defense_diff": h_attack - a_defense, "elo_weighted_xg_diff": ((h_s["elo"] + home_adv) - a_s["elo"]) * (h_s["xg"] - a_s["xg"]),
                "home_att_scaled": h_attack * avg_l_goals, "away_def_scaled": a_defense * avg_l_goals,
                "npxg_diff": h_s["npxg"] - a_s["npxg"], "npg_diff": h_s["npg_rate"] - a_s["npg_rate"],
                "ema_xg_diff": h_s["ema_xg"] - a_s["ema_xg"], "ema_goals_diff": h_s["ema_goals"] - a_s["ema_goals"],
                "xg_ag_diff": h_s["xg_ag"] - a_s["xg_ag"], "ema_xg_ag_diff": h_s["ema_xg_ag"] - a_s["ema_xg_ag"],
                "ref_strictness_index": r_s["strictness"], "ref_home_bias": r_s["h_win_bias"], "ref_card_intensity": r_s["card_intensity"], "match_total_expected": h_s["xg"] + a_s["xg"],
                "Combined_SOT": h_s["sot_rate"] + a_s["sot_rate"],
                "xg_volatility": abs(h_s["xg"] - h_s["ema_xg"]) + abs(a_s["xg"] - a_s["ema_xg"]),
                "field_tilt": h_s["field_tilt"] - a_s["field_tilt"],
                "intensity_diff": h_s["intensity"] - a_s["intensity"],
                "tilt_clash": h_s["field_tilt"] * a_s["intensity"],
                "chaos_factor": h_s["intensity"] * a_s["intensity"],
                "tactical_trap": h_s["field_tilt"] / max(a_s["efficiency"], 0.1),
                "performance_diff": h_s["performance_quality"] - a_s["performance_quality"],
                "wage_efficiency_diff": h_s["wage_efficiency"] - a_s["wage_efficiency"],
                "home_efficiency": h_s["efficiency"], "away_efficiency": a_s["efficiency"], "efficiency_diff": h_s["efficiency"] - a_s["efficiency"],
                "home_goal_std": h_s["goal_std"], "away_goal_std": a_s["goal_std"], "goal_volatility_diff": h_s["goal_std"] - a_s["goal_std"],
                "home_rustiness": h_rest["rustiness"], "away_rustiness": a_rest["rustiness"],
                "home_fav_rustiness": h_rest["rustiness"] * max(0, (h_s["elo"] + home_adv) - a_s["elo"]) / 400.0,
                "away_fav_rustiness": a_rest["rustiness"] * max(0, a_s["elo"] - (h_s["elo"] + home_adv)) / 400.0,
                "home_short_rest_vuln": h_rest["short_rest"] * h_s["concede_rate"], "away_short_rest_vuln": a_rest["short_rest"] * a_s["concede_rate"],
                "home_pts_gap_top": h_s["pts_gap_top"], "away_pts_gap_top": a_s["pts_gap_top"],
                "home_pts_gap_bott": h_s["pts_gap_bott"], "away_pts_gap_bott": a_s["pts_gap_bott"],
                "elo_xg_gap_h": h_s["elo"] - (h_s["xg"] * 500), "elo_xg_gap_a": a_s["elo"] - (a_s["xg"] * 500),
                "home_market_value": h_mv, "away_market_value": a_mv, "market_value_diff": h_mv - a_mv,
                "home_goal_rate": h_s["goal_rate"], "away_goal_rate": a_s["goal_rate"],
                "home_concede_rate": h_s["concede_rate"], "away_concede_rate": a_s["concede_rate"],
                "home_clean_sheet_rate": h_s["clean_sheet_rate"], "away_clean_sheet_rate": a_s["clean_sheet_rate"],
                "home_sot_rate": h_s["sot_rate"], "away_sot_rate": a_s["sot_rate"],
                "goal_total_form": h_s["goal_rate"] + a_s["goal_rate"], "btts_form": min(h_s["goal_rate"], a_s["goal_rate"]),
                "home_rest_days_all": h_rest["rest_days_all"], "away_rest_days_all": a_rest["rest_days_all"], "rest_diff_all": h_rest["rest_days_all"] - a_rest["rest_days_all"],
                "home_short_rest": h_rest["short_rest"], "away_short_rest": a_rest["short_rest"],
                "close_drift_h": (1.0/m.close_h) - (1.0/m.home_odds) if m.close_h and m.home_odds else 0.0,
                "close_drift_a": (1.0/m.close_a) - (1.0/m.away_odds) if m.close_a and m.away_odds else 0.0,
            }

            # --- Elo win probabilities (non-linear Elo → probability conversion) ---
            _elo_p = elo_win_probability(h_s["elo"], a_s["elo"], home_adv)
            feats["elo_win_prob_h"] = _elo_p["h"]
            feats["elo_win_prob_a"] = _elo_p["a"]
            feats["elo_draw_prob"]  = _elo_p["d"]

            # --- Margin-removed implied probabilities from opening odds ---
            _imp = normalized_implied_probabilities(m.home_odds, m.draw_odds, m.away_odds)
            feats["imp_prob_h"] = _imp["H"]
            feats["imp_prob_d"] = _imp["D"]
            feats["imp_prob_a"] = _imp["A"]

            # --- Closing line implied probabilities (fall back to opening if unavailable) ---
            if m.close_h and m.close_d and m.close_a:
                _cimp = normalized_implied_probabilities(m.close_h, m.close_d, m.close_a)
                feats["close_imp_prob_h"] = _cimp["H"]
                feats["close_imp_prob_a"] = _cimp["A"]
            else:
                feats["close_imp_prob_h"] = _imp["H"]
                feats["close_imp_prob_a"] = _imp["A"]

            # --- Elo vs market disagreement (model edge detection) ---
            feats["elo_vs_market_h"] = _elo_p["h"] - feats["imp_prob_h"]
            feats["elo_vs_market_a"] = _elo_p["a"] - feats["imp_prob_a"]

            # --- Elo stability (consistency of recent Elo history) ---
            feats["home_elo_std"] = h_s["elo_std"]
            feats["away_elo_std"] = a_s["elo_std"]
            feats["elo_std_diff"]  = h_s["elo_std"] - a_s["elo_std"]

            # --- Enhanced H2H features (recency-weighted head-to-head history) ---
            _h2h = compute_h2h_features(m.home_team, m.away_team, h2h_history, m.date)
            feats["h2h_home_win_rate"] = _h2h["h2h_home_win_rate"]
            feats["h2h_goal_diff"]     = _h2h["h2h_goal_diff"]
            feats["h2h_recency"]       = _h2h["h2h_recency"]

            # --- Tournament context features ---
            t_context = match_tournament_context(m)
            feats.update(t_context)

            # Ensure all features are finite
            for k, v in feats.items():
                if not np.isfinite(v): feats[k] = 0.0
            
            # CHANGE: exponential recency weighting — recent matches weighted up to 4x more
            days_since_2021 = (m.date - datetime(2021, 1, 1)).days
            recency_weight = float(min(np.exp(days_since_2021 / 730.0), 4.0))
            dnb = 1 if m.result == "H" else 0 if m.result == "A" else None
            examples.append(Example(m, feats, m.result, dnb_target=dnb, weight=recency_weight))
        
        pair = tuple(sorted([m.home_team, m.away_team]))
        res = 1.0 if m.result == "H" else (-1.0 if m.result == "A" else 0.0)
        if m.home_team != pair[0]: res *= -1
        # Store richer H2H record: goal difference from pair[0] perspective
        gd = m.home_goals - m.away_goals if m.home_team == pair[0] else m.away_goals - m.home_goals
        h2h_history.setdefault(pair, {"records": deque(maxlen=6), "simple": deque(maxlen=3)})
        h2h_history[pair]["records"].append({"date": m.date, "gd": gd})
        h2h_history[pair]["simple"].append(res)
        
        h_adv_xg = xg_map.get(f"{m.date.strftime('%Y-%m-%d')}_{m.home_team}", {})
        a_adv_xg = xg_map.get(f"{m.date.strftime('%Y-%m-%d')}_{m.away_team}", {})
        
        h_xg = h_adv_xg.get("xg_for", m.home_xg or 1.2)
        h_xg_ag = h_adv_xg.get("xg_ag", m.away_xg or 1.2)
        a_xg = a_adv_xg.get("xg_for", m.away_xg or 1.0)
        a_xg_ag = a_adv_xg.get("xg_ag", m.home_xg or 1.2)
        
        ss_res = ss_map.get(f"{m.date.strftime('%Y-%m-%d')}_{m.home_team}", (6.7, 6.7))
        h_ss, a_ss = ss_res if isinstance(ss_res, tuple) else (6.7, 6.7)

        h_h.update(m.home_goals, m.away_goals, a_s["elo"], h_xg, h_xg_ag, m.home_sot, m.away_sot, True, m.date, a_s["elo"] > 1750, pens_for=m.home_pens, season=season, deep_for=h_adv_xg.get("deep_for", 5), deep_ag=h_adv_xg.get("deep_ag", 5), ppda=h_adv_xg.get("ppda", 12.0), ss_rating=h_ss)
        a_h.update(m.away_goals, m.home_goals, h_s["elo"], a_xg, a_xg_ag, m.away_sot, m.home_sot, False, m.date, h_s["elo"] > 1750, pens_for=m.away_pens, season=season, deep_for=a_adv_xg.get("deep_for", 5), deep_ag=a_adv_xg.get("deep_ag", 5), ppda=a_adv_xg.get("ppda", 12.0), ss_rating=a_ss)
        r_h.update(m.result, m.home_goals + m.away_goals, m.home_yellows, m.away_yellows, m.home_reds, m.away_reds, m.home_fouls, m.away_fouls)
        home_result_val = 1.0 if m.home_goals > m.away_goals else (0.5 if m.home_goals == m.away_goals else 0.0)
        l_deque.append((m.home_goals + m.away_goals, h_xg + a_xg, home_result_val))
        
    return examples, (histories, h2h_history, league_stats, ref_stats)

def build_fixture_examples(fixtures: list[MatchRow], state: tuple, injury_data: dict = None, impact_data: dict = None, all_comp_calendar: dict[str, list[datetime]] | None = None):
    histories, h2h_history, league_stats, ref_stats = state; examples = []; inj_map = injury_data or {}; imp_map = impact_data or {}; rest_calendar = all_comp_calendar or {}
    club_elo_map = load_club_elo_data()
    world_elo_map = load_world_elo_data()
    team_values = load_team_market_values()
    for f in fixtures:
        season = f"{f.date.year}_WC" if f.league_code == "WC" else f"{f.date.year if f.date.month < 8 else f.date.year+1}_{f.league_code}"
        h_h, a_h = histories.get(f.home_team, TeamHistory()), histories.get(f.away_team, TeamHistory())
        r_h = ref_stats.get(f.referee, RefereeHistory())
        league_pts = [h.league_points for h in histories.values() if h.current_season == season]
        leader_pts = max(league_pts) if league_pts else 0
        bottom_pts = min(league_pts) if league_pts else 0
        h_s, a_s = h_h.snapshot(f.date, leader_pts, bottom_pts), a_h.snapshot(f.date, leader_pts, bottom_pts)
        r_s = r_h.snapshot()
        if f.league_code == "WC":
            p_elo_h = get_world_elo(f.home_team, f.date, world_elo_map)
            p_elo_a = get_world_elo(f.away_team, f.date, world_elo_map)
        else:
            p_elo_h = get_club_elo(f.home_team, f.date, club_elo_map)
            p_elo_a = get_club_elo(f.away_team, f.date, club_elo_map)
        if p_elo_h: h_s["elo"] = p_elo_h
        if p_elo_a: a_s["elo"] = p_elo_a
        h_rest, a_rest = rest_snapshot(f.home_team, f.date, rest_calendar), rest_snapshot(f.away_team, f.date, rest_calendar)
        l_deque = league_stats.get(f.league_code, [])

        # Refined Home Advantage - dynamic estimate, same as build_examples
        base_adv = _dynamic_home_advantage(f.league_code, l_deque)
        home_adv = 0 if f.neutral else base_adv

        avg_l_goals, avg_l_xg = np.mean([x[0] for x in l_deque]) if l_deque else 2.7, np.mean([x[1] for x in l_deque]) if l_deque else 2.5
        h_att_inj, h_def_inj, h_imp_val = get_active_impact_score(f.home_team, f.date, inj_map, imp_map)
        a_att_inj, a_def_inj, a_imp_val = get_active_impact_score(f.away_team, f.date, inj_map, imp_map)
        pair = tuple(sorted([f.home_team, f.away_team])); h2h_val = np.mean(h2h_history.get(pair, {}).get("simple", [0.0]) or [0.0])
        if f.home_team != pair[0]: h2h_val *= -1
        h_attack = (0.7 * h_s["xg"] + 0.3 * h_s["goals_5"]) - (h_att_inj / 100.0)
        a_defense = (0.7 * a_s["concede_rate"] + 0.3 * a_s["a_only"]) + (a_def_inj / 100.0)
        if f.league_code == "WC":
            h_mv, a_mv = 0.0, 0.0
        else:
            h_mv, a_mv = team_values.get(f.home_team, 100.0), team_values.get(f.away_team, 100.0)
        feats = {
            "league_id": LEAGUE_ID_MAP.get(f.league_code, 1.0), "league_avg_goals": avg_l_goals, "league_avg_xg": avg_l_xg,
            "club_elo_diff": h_s["elo"] - a_s["elo"],
            "home_elo": h_s["elo"], "away_elo": a_s["elo"], "elo_diff": (h_s["elo"] + home_adv) - a_s["elo"],
            "home_elo_venue": h_s["elo_h"], "away_elo_venue": a_s["elo_a"], "elo_venue_diff": h_s["elo_h"] - a_s["elo_a"],
            "home_xg": h_s["xg"], "away_xg": a_s["xg"], "xg_diff_rolling": h_s["xg"] - a_s["xg"],
            "home_ppg_5": h_s["ppg_5"], "away_ppg_5": a_s["ppg_5"], "form_5_ppg_diff": h_s["ppg_5"] - a_s["ppg_5"],
            "momentum_diff": h_s["momentum"], "top_tier_performance_diff": h_s["top_perf"] - a_s["top_perf"],
            "form_5_goals_diff": h_s["goals_5"] - a_s["goals_5"], "form_5_xg_diff": h_s["xg_5"] - a_s["xg_5"],
            "att_inj_impact_diff": h_att_inj - a_att_inj, "def_inj_impact_diff": h_def_inj - a_def_inj,
            "player_impact_ppg_diff": h_imp_val - a_imp_val, "is_injury_tracked": 1 if (f.home_team in inj_map or f.away_team in inj_map) else 0,
            "fatigue_diff": h_s["fatigue"] - a_s["fatigue"], "congestion_diff": h_rest["congestion_score"] - a_rest["congestion_score"],
            "h2h_dominance": h2h_val, "elo_velocity_diff": h_s["velocity"] - a_s["velocity"],
            "draw_propensity_diff": h_s["draw_rate"] - a_s["draw_rate"], "low_scoring_bias_diff": h_s["under_25_rate"] - a_s["under_25_rate"],
            "home_only_xg_strength": h_s["h_only"], "away_only_defense_weakness": a_s["a_only"],
            "home_attack_strength": h_attack, "away_defense_weakness": a_defense,
            "attack_defense_diff": h_attack - a_defense, "elo_weighted_xg_diff": ((h_s["elo"] + home_adv) - a_s["elo"]) * (h_s["xg"] - a_s["xg"]),
            "home_att_scaled": h_attack * avg_l_goals, "away_def_scaled": a_defense * avg_l_goals,
            "npxg_diff": h_s["npxg"] - a_s["npxg"], "npg_diff": h_s["npg_rate"] - a_s["npg_rate"],
            "ema_xg_diff": h_s["ema_xg"] - a_s["ema_xg"], "ema_goals_diff": h_s["ema_goals"] - a_s["ema_goals"],
            "xg_ag_diff": h_s["xg_ag"] - a_s["xg_ag"], "ema_xg_ag_diff": h_s["ema_xg_ag"] - a_s["ema_xg_ag"],
            "ref_strictness_index": r_s["strictness"], "ref_home_bias": r_s["h_win_bias"], "ref_card_intensity": r_s["card_intensity"], "match_total_expected": h_s["xg"] + a_s["xg"],
            "Combined_SOT": h_s["sot_rate"] + a_s["sot_rate"],
            "xg_volatility": abs(h_s["xg"] - h_s["ema_xg"]) + abs(a_s["xg"] - a_s["ema_xg"]),
            "field_tilt": h_s["field_tilt"] - a_s["field_tilt"],
            "intensity_diff": h_s["intensity"] - a_s["intensity"],
            "tilt_clash": h_s["field_tilt"] * a_s["intensity"],
            "chaos_factor": h_s["intensity"] * a_s["intensity"],
            "tactical_trap": h_s["field_tilt"] / max(a_s["efficiency"], 0.1),
            "performance_diff": h_s["performance_quality"] - a_s["performance_quality"],
            "wage_efficiency_diff": h_s["wage_efficiency"] - a_s["wage_efficiency"],
            "home_efficiency": h_s["efficiency"], "away_efficiency": a_s["efficiency"], "efficiency_diff": h_s["efficiency"] - a_s["efficiency"],
            "home_goal_std": h_s["goal_std"], "away_goal_std": a_s["goal_std"], "goal_volatility_diff": h_s["goal_std"] - a_s["goal_std"],
            "home_rustiness": h_rest["rustiness"], "away_rustiness": a_rest["rustiness"],
            "home_fav_rustiness": h_rest["rustiness"] * max(0, (h_s["elo"] + home_adv) - a_s["elo"]) / 400.0,
            "away_fav_rustiness": a_rest["rustiness"] * max(0, a_s["elo"] - (h_s["elo"] + home_adv)) / 400.0,
            "home_short_rest_vuln": h_rest["short_rest"] * h_s["concede_rate"], "away_short_rest_vuln": a_rest["short_rest"] * a_s["concede_rate"],
            "home_pts_gap_top": h_s["pts_gap_top"], "away_pts_gap_top": a_s["pts_gap_top"],
            "home_pts_gap_bott": h_s["pts_gap_bott"], "away_pts_gap_bott": a_s["pts_gap_bott"],
            "elo_xg_gap_h": h_s["elo"] - (h_s["xg"] * 500), "elo_xg_gap_a": a_s["elo"] - (a_s["xg"] * 500),
            "home_market_value": h_mv, "away_market_value": a_mv, "market_value_diff": h_mv - a_mv,
            "home_goal_rate": h_s["goal_rate"], "away_goal_rate": a_s["goal_rate"],
            "home_concede_rate": h_s["concede_rate"], "away_concede_rate": a_s["concede_rate"],
            "home_clean_sheet_rate": h_s["clean_sheet_rate"], "away_clean_sheet_rate": a_s["clean_sheet_rate"],
            "home_sot_rate": h_s["sot_rate"], "away_sot_rate": a_s["sot_rate"],
            "goal_total_form": h_s["goal_rate"] + a_s["goal_rate"], "btts_form": min(h_s["goal_rate"], a_s["goal_rate"]),
            "home_rest_days_all": h_rest["rest_days_all"], "away_rest_days_all": a_rest["rest_days_all"], "rest_diff_all": h_rest["rest_days_all"] - a_rest["rest_days_all"],
            "home_short_rest": h_rest["short_rest"], "away_short_rest": a_rest["short_rest"],
            "close_drift_h": (1.0/f.close_h) - (1.0/f.home_odds) if f.close_h and f.home_odds else 0.0,
            "close_drift_a": (1.0/f.close_a) - (1.0/f.away_odds) if f.close_a and f.away_odds else 0.0,
        }

        # --- Elo win probabilities ---
        # Was recomputing a *second*, static, neutral-flag-blind home-
        # advantage value here, inconsistent with the dynamic, neutral-aware
        # `home_adv` already computed above for this same fixture's other
        # features. Reuse the one value.
        _elo_p = elo_win_probability(h_s["elo"], a_s["elo"], home_adv)
        feats["elo_win_prob_h"] = _elo_p["h"]
        feats["elo_win_prob_a"] = _elo_p["a"]
        feats["elo_draw_prob"]  = _elo_p["d"]

        # --- Margin-removed implied probabilities from opening odds ---
        _imp = normalized_implied_probabilities(f.home_odds, f.draw_odds, f.away_odds)
        feats["imp_prob_h"] = _imp["H"]
        feats["imp_prob_d"] = _imp["D"]
        feats["imp_prob_a"] = _imp["A"]

        # --- Closing line implied probabilities ---
        if f.close_h and f.close_d and f.close_a:
            _cimp = normalized_implied_probabilities(f.close_h, f.close_d, f.close_a)
            feats["close_imp_prob_h"] = _cimp["H"]
            feats["close_imp_prob_a"] = _cimp["A"]
        else:
            feats["close_imp_prob_h"] = _imp["H"]
            feats["close_imp_prob_a"] = _imp["A"]

        # --- Elo vs market disagreement ---
        feats["elo_vs_market_h"] = _elo_p["h"] - feats["imp_prob_h"]
        feats["elo_vs_market_a"] = _elo_p["a"] - feats["imp_prob_a"]

        # --- Elo stability ---
        feats["home_elo_std"] = h_s["elo_std"]
        feats["away_elo_std"] = a_s["elo_std"]
        feats["elo_std_diff"]  = h_s["elo_std"] - a_s["elo_std"]

        # --- Enhanced H2H features ---
        _h2h = compute_h2h_features(f.home_team, f.away_team, h2h_history, f.date)
        feats["h2h_home_win_rate"] = _h2h["h2h_home_win_rate"]
        feats["h2h_goal_diff"]     = _h2h["h2h_goal_diff"]
        feats["h2h_recency"]       = _h2h["h2h_recency"]

        # --- Tournament context features ---
        t_context = match_tournament_context(f)
        feats.update(t_context)

        # Ensure all features are finite
        for k, v in feats.items():
            if not np.isfinite(v): feats[k] = 0.0
            
        examples.append(Example(f, feats))
    return examples

def load_all_competitions_calendar(path: str = f"{CLUB_DATA_DIR}/matches.csv") -> dict[str, list[datetime]]:
    calendar = {}
    if os.path.exists(path):
        df = pd.read_csv(path)
        for _, r in df.iterrows():
            try:
                d = datetime.strptime(r['date'], "%Y-%m-%d")
                t = canonical_team_name(r['team'])
                calendar.setdefault(t, []).append(d)
            except: continue
    for team in calendar:
        calendar[team] = sorted(list(set(calendar[team])))
    return calendar
