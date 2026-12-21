"""
Anytime-goalscorer probabilities.

The match model already predicts each team's expected goals (lambda). This
module shares that lambda out among the team's players:

  1. Threat per 90 for every player, from his recent matches for the team
     (exponentially weighted: recent games count most):
        threat = W_NPG * non-penalty goals + W_SOT * shots on target
                 + W_OFF * other shots
     shrunk toward a per-position prior so a player with 40 minutes of data
     is not rated off one lucky shot.
  2. Expected minutes in the next match: from the confirmed lineup when ESPN
     has published it (about an hour before kick-off), otherwise from his
     recent minutes.
  3. The team's expected non-penalty, non-own-goal goals are split in
     proportion to threat x minutes; the team's expected penalty goals go to
     its usual penalty taker if he is expected to play.
  4. P(scores at least once) = 1 - exp(-mu).

Data: data/club/players/<league>/<season>.csv from
scripts/download_espn_players.py (ESPN, no player xG: shots are the proxy).
Validated by scripts/scorer_backtest.py.
"""
from __future__ import annotations

import glob
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

import pandas as pd

from football_predictor.data import CLUB_DATA_DIR
from football_predictor.odds_api import name_similarity

PLAYERS_DIR = f"{CLUB_DATA_DIR}/players"

# Threat weights. Tuned on Jan-Jun 2026 by scripts/scorer_backtest.py --tune.
W_NPG, W_SOT, W_OFF = 0.0, 0.10, 0.04  # past goals add nothing once shots are counted
HALF_LIFE = 10          # team matches
HISTORY = 30            # team matches looked back for threat
PRIOR_MATCHES = 1.0     # strength of the position prior, in 90-minute matches
POS_PRIOR = {"F": 0.40, "M": 0.15, "D": 0.05, "G": 0.0}  # threat per 90
OWN_GOAL_FRAC = 0.03    # share of a team's goals that are opponents' own goals
PEN_RATE = 0.12         # penalty attempts per team match (fallback when no league history)
PEN_CONV = 0.78

_POS = {"G": "G", "GK": "G"}
for p in ("CB", "LB", "RB", "CD", "CD-L", "CD-R", "LWB", "RWB", "D", "SW", "LCB", "RCB"):
    _POS[p] = "D"
for p in ("DM", "CM", "LM", "RM", "AM", "M", "CM-L", "CM-R", "AM-L", "AM-R", "LDM", "RDM", "CDM", "CAM"):
    _POS[p] = "M"
for p in ("F", "CF", "ST", "LW", "RW", "CF-L", "CF-R", "SS", "FW", "LF", "RF"):
    _POS[p] = "F"


def pos_group(abbr: str | None) -> str | None:
    return _POS.get(abbr.upper()) if isinstance(abbr, str) else None  # blank positions load as NaN


def load_player_matches(players_dir: str = PLAYERS_DIR) -> pd.DataFrame:
    """All downloaded player-match rows of completed matches."""
    files = [f for f in glob.glob(f"{players_dir}/*/*.csv") if "/raw/" not in f]
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f, dtype={"player_id": str, "event_id": str}) for f in files], ignore_index=True)
    df = df[df["status"] == "post"].copy()
    df["date"] = pd.to_datetime(df["date"])
    for c in ("minutes", "goals", "penalty_goals", "penalty_attempts", "own_goals", "shots", "shots_on_target", "started"):
        if c not in df:
            df[c] = 0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    df = df.drop_duplicates(["event_id", "player_id"])
    return df.sort_values(["date", "event_id"]).reset_index(drop=True)


def map_team_names(espn_teams, our_teams, min_score: float = 0.75) -> dict:
    """ESPN display name -> our (football-data) name, one-to-one by best similarity."""
    pairs = sorted(((name_similarity(o, e), e, o) for e in espn_teams for o in our_teams), reverse=True)
    out, used = {}, set()
    for s, e, o in pairs:
        if s < min_score:
            break
        if e not in out and o not in used:
            out[e] = o
            used.add(o)
    return out


@dataclass
class PlayerRating:
    player_id: str
    player: str
    pos: str | None
    threat90: float
    exp_minutes: float
    pen_weight: float
    last_seen: datetime
    started_last: bool = False
    comps: tuple = ()  # weighted (np goals, shots on target, other shots, minutes)


@dataclass
class TeamIndex:
    """Per-team match history, built once from the player-match table."""
    df: pd.DataFrame
    by_team: dict = field(default_factory=dict)      # espn team -> DataFrame of its rows
    league_pen_rate: dict = field(default_factory=dict)

    @classmethod
    def build(cls, df: pd.DataFrame) -> "TeamIndex":
        idx = cls(df=df)
        for team, g in df.groupby("team"):
            idx.by_team[team] = g
        # Penalty attempts per team match, per league, from all history.
        for lg, g in df.groupby("league"):
            n_team_matches = g.groupby(["event_id", "team"]).ngroups
            if n_team_matches:
                idx.league_pen_rate[lg] = float(g["penalty_attempts"].sum()) / n_team_matches
        return idx


def threat_per90(comps: tuple, pos: str | None, w=(W_NPG, W_SOT, W_OFF), prior_matches: float | None = None) -> float:
    k = PRIOR_MATCHES if prior_matches is None else prior_matches
    npg, sot, off, mins = comps
    return (w[0] * npg + w[1] * sot + w[2] * off + k * POS_PRIOR.get(pos, 0.12)) / (mins / 90.0 + k)


def rate_players(index: TeamIndex, team: str, before: datetime,
                 w=(W_NPG, W_SOT, W_OFF), half_life: float = HALF_LIFE, history: int = HISTORY) -> list[PlayerRating]:
    """Ratings for one team's players using only matches strictly before `before`."""
    g = index.by_team.get(team)
    if g is None:
        return []
    g = g[g["date"] < pd.Timestamp(before)]
    if g.empty:
        return []
    events = g[["event_id", "date"]].drop_duplicates().sort_values("date", ascending=False).head(history)
    order = {eid: k for k, eid in enumerate(events["event_id"])}  # 0 = most recent
    g = g[g["event_id"].isin(order)].copy()
    g["age"] = g["event_id"].map(order)
    g["w"] = 0.5 ** (g["age"] / half_life)
    g["npg"] = g["goals"] - g["penalty_goals"]
    g["off"] = (g["shots"] - g["shots_on_target"]).clip(lower=0)
    recent5 = set(events["event_id"].head(5))
    last_eid = events["event_id"].iloc[0]
    ratings = []
    for pid, p in g.groupby("player_id"):
        pos = p["position"].map(pos_group).dropna()
        pos = pos.mode().iloc[0] if not pos.empty else None
        mins_w = float((p["w"] * p["minutes"]).sum())
        comps = (float((p["w"] * p["npg"]).sum()), float((p["w"] * p["shots_on_target"]).sum()),
                 float((p["w"] * p["off"]).sum()), mins_w)
        threat90 = threat_per90(comps, pos, w)
        # Expected minutes: recency-weighted average over the team's last five
        # matches, counting matches he missed as 0.
        r5 = p[p["event_id"].isin(recent5)]
        wts = [0.5 ** (order[e] / 2.0) for e in events["event_id"].head(5)]
        mins = {e: float(m) for e, m in zip(r5["event_id"], r5["minutes"])}
        exp_min = sum(wt * mins.get(e, 0.0) for wt, e in zip(wts, events["event_id"].head(5))) / sum(wts)
        ratings.append(PlayerRating(
            player_id=pid, player=p["player"].iloc[-1], pos=pos, threat90=threat90, exp_minutes=exp_min,
            pen_weight=float((p["w"] * p["penalty_attempts"]).sum()),
            last_seen=p["date"].max().to_pydatetime(),
            started_last=bool(((p["event_id"] == last_eid) & (p["started"] > 0)).any()), comps=comps))
    return ratings


def apply_lineup(ratings: list[PlayerRating], lineup: dict) -> list[PlayerRating]:
    """Use a confirmed lineup {player_id: 'starter'|'sub'} for expected minutes."""
    out = []
    for r in ratings:
        role = lineup.get(r.player_id)
        if role == "starter":
            r.exp_minutes = 80.0 if r.pos != "G" else 90.0
        elif role == "sub":
            r.exp_minutes = 12.0
        else:
            r.exp_minutes = 0.0
        out.append(r)
    return out


def scorer_probabilities(ratings: list[PlayerRating], team_lambda: float, league: str | None = None,
                         index: TeamIndex | None = None) -> list[tuple[PlayerRating, float, float]]:
    """[(rating, mu, P(anytime))] sorted by probability, for players expected to play."""
    active = [r for r in ratings if r.exp_minutes > 1.0]
    if not active or team_lambda <= 0:
        return []
    pen_rate = (index.league_pen_rate.get(league) if index and league else None) or PEN_RATE
    lam_pen = pen_rate * PEN_CONV
    lam_og = OWN_GOAL_FRAC * team_lambda
    lam_np = max(team_lambda - lam_pen - lam_og, 0.05)
    total = sum(r.threat90 * r.exp_minutes for r in active)
    taker = max(active, key=lambda r: (r.pen_weight, r.threat90 * (r.pos == "F")))
    if taker.pen_weight <= 0:
        taker = max(active, key=lambda r: r.threat90 * min(r.exp_minutes, 90))
    out = []
    for r in active:
        mu = lam_np * r.threat90 * r.exp_minutes / total
        if r is taker:
            mu += lam_pen * min(r.exp_minutes, 90) / 90.0
        out.append((r, mu, 1.0 - math.exp(-mu)))
    return sorted(out, key=lambda x: -x[2])


# ---------------------------------------------------------------------------
# Live use from predict.py
# ---------------------------------------------------------------------------
class ScorerPredictor:
    """Loads player history once and answers per-fixture queries by our team names."""

    def __init__(self, players_dir: str = PLAYERS_DIR):
        self.df = load_player_matches(players_dir)
        self.index = TeamIndex.build(self.df) if not self.df.empty else None
        self._name_cache: dict = {}
        self.espn_teams_by_league = defaultdict(set)
        for lg, t in self.df[["league", "team"]].drop_duplicates().itertuples(index=False) if not self.df.empty else []:
            self.espn_teams_by_league[lg].add(t)

    @property
    def available(self) -> bool:
        return self.index is not None

    def espn_name(self, our_name: str, league_code: str) -> str | None:
        key = (our_name, league_code)
        if key in self._name_cache:
            return self._name_cache[key]
        espn_lg = ESPN_CODES.get(league_code)
        candidates = set(self.espn_teams_by_league.get(espn_lg, set()))
        # No cross-league fallback: when a league's data is missing it would pick
        # a similarly named club from another division.
        best = max(candidates, key=lambda e: name_similarity(our_name, e), default=None)
        # Stricter than odds matching (no date/opponent to confirm the pair):
        # "Wolves" vs "Everton" scores 0.6, real spellings score >= 0.8.
        if best is not None and name_similarity(our_name, best) < 0.75:
            best = None
        self._name_cache[key] = best
        return best

    def predict(self, our_team: str, league_code: str, date: datetime, team_lambda: float,
                lineup: dict | None = None, top: int = 5):
        if not self.available:
            return []
        team = self.espn_name(our_team, league_code)
        if team is None:
            return []
        ratings = rate_players(self.index, team, date)
        if lineup:
            ratings = apply_lineup(ratings, lineup)
        return scorer_probabilities(ratings, team_lambda, ESPN_CODES.get(league_code), self.index)[:top]


ESPN_CODES = {"E0": "eng.1", "E1": "eng.2", "SP1": "esp.1", "SP2": "esp.2", "D1": "ger.1",
              "D2": "ger.2", "I1": "ita.1", "I2": "ita.2", "F1": "fra.1", "F2": "fra.2"}


def fetch_lineups(league_code: str, date: datetime) -> dict:
    """Confirmed lineups ESPN has published for a league's matches on a date.

    Returns {espn team display name: {player_id: 'starter'|'sub'}}; empty when
    lineups are not out yet (usually until about an hour before kick-off)."""
    import json
    import urllib.request
    lg = ESPN_CODES.get(league_code)
    if not lg:
        return {}
    base = "https://site.api.espn.com/apis/site/v2/sports/soccer"

    def get(url):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode("utf-8"))

    out = {}
    try:
        sb = get(f"{base}/{lg}/scoreboard?dates={date.strftime('%Y%m%d')}")
        for ev in sb.get("events") or []:
            summ = get(f"{base}/{lg}/summary?event={ev['id']}")
            for r in summ.get("rosters") or []:
                roster = r.get("roster") or []
                if not any(p.get("starter") for p in roster):
                    continue
                out[r["team"]["displayName"]] = {
                    (p.get("athlete") or {}).get("id"): ("starter" if p.get("starter") else "sub") for p in roster}
    except Exception:
        return out
    return out
