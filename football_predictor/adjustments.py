from __future__ import annotations

import csv
import math
from dataclasses import dataclass

from football_predictor.data import MatchRow


def _safe_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def match_key(match: MatchRow) -> tuple[str, str, str, str]:
    return (
        str(match.date.date()),
        match.league_code.strip().lower(),
        match.home_team.strip().lower(),
        match.away_team.strip().lower(),
    )


@dataclass
class TeamXG:
    xg_for_5: float = 0.0
    xg_against_5: float = 0.0
    goals_for_5: float = 0.0
    goals_against_5: float = 0.0
    cards_5: float = 0.0


@dataclass
class TeamInjury:
    players_out: float = 0.0
    doubtful_players: float = 0.0
    impact_absent_xi: float = 0.0

    @property
    def severity(self) -> float:
        return 0.12 * self.players_out + 0.05 * self.doubtful_players + 0.35 * self.impact_absent_xi


@dataclass
class LiveState:
    minute: float = 0.0
    home_goals: float = 0.0
    away_goals: float = 0.0
    home_yellows: float = 0.0
    away_yellows: float = 0.0
    home_reds: float = 0.0
    away_reds: float = 0.0
    home_xg: float = 0.0
    away_xg: float = 0.0


@dataclass
class EnrichmentBundle:
    team_xg: dict[str, TeamXG]
    injuries: dict[str, TeamInjury]
    live_states: dict[tuple[str, str, str, str], LiveState]


def load_team_xg(path: str | None) -> dict[str, TeamXG]:
    if not path:
        return {}
    rows: dict[str, TeamXG] = {}
    with open(path, "r", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            team = row["team"].strip().lower()
            rows[team] = TeamXG(
                xg_for_5=_safe_float(row.get("xg_for_5")),
                xg_against_5=_safe_float(row.get("xg_against_5")),
                goals_for_5=_safe_float(row.get("goals_for_5")),
                goals_against_5=_safe_float(row.get("goals_against_5")),
                cards_5=_safe_float(row.get("cards_5")),
            )
    return rows


def load_injuries(path: str | None) -> dict[str, TeamInjury]:
    if not path:
        return {}
    rows: dict[str, TeamInjury] = {}
    with open(path, "r", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            team = row["team"].strip().lower()
            rows[team] = TeamInjury(
                players_out=_safe_float(row.get("players_out")),
                doubtful_players=_safe_float(row.get("doubtful_players")),
                impact_absent_xi=_safe_float(row.get("impact_absent_xi")),
            )
    return rows


def load_live_state(path: str | None) -> dict[tuple[str, str, str, str], LiveState]:
    if not path:
        return {}
    rows: dict[tuple[str, str, str, str], LiveState] = {}
    with open(path, "r", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            key = (
                row["date"].strip(),
                row["league_code"].strip().lower(),
                row["home_team"].strip().lower(),
                row["away_team"].strip().lower(),
            )
            rows[key] = LiveState(
                minute=_safe_float(row.get("minute")),
                home_goals=_safe_float(row.get("home_goals")),
                away_goals=_safe_float(row.get("away_goals")),
                home_yellows=_safe_float(row.get("home_yellows")),
                away_yellows=_safe_float(row.get("away_yellows")),
                home_reds=_safe_float(row.get("home_reds")),
                away_reds=_safe_float(row.get("away_reds")),
                home_xg=_safe_float(row.get("home_xg")),
                away_xg=_safe_float(row.get("away_xg")),
            )
    return rows


def load_enrichments(
    xg_file: str | None = None,
    injuries_file: str | None = None,
    live_state_file: str | None = None,
) -> EnrichmentBundle:
    return EnrichmentBundle(
        team_xg=load_team_xg(xg_file),
        injuries=load_injuries(injuries_file),
        live_states=load_live_state(live_state_file),
    )


def _softmax(log_scores: dict[str, float]) -> dict[str, float]:
    max_score = max(log_scores.values())
    exps = {key: math.exp(value - max_score) for key, value in log_scores.items()}
    total = sum(exps.values()) or 1.0
    return {key: value / total for key, value in exps.items()}


def _rank_reasons(reasons: list[tuple[str, float]], target_label: str) -> list[str]:
    ranked = sorted(reasons, key=lambda item: item[1], reverse=True)
    output = [f"{text} supports {target_label} ({effect:+.2f} score)" for text, effect in ranked[:3] if effect > 0]
    return output


# Change line ~126 to include adjustment_scale
def apply_adjustments(match: MatchRow, prediction: dict[str, object], enrichments: EnrichmentBundle, adjustment_scale: float = 1.0) -> dict[str, object]:
    home_team = match.home_team.strip().lower()
    away_team = match.away_team.strip().lower()
    home_xg = enrichments.team_xg.get(home_team, TeamXG())
    away_xg = enrichments.team_xg.get(away_team, TeamXG())
    home_inj = enrichments.injuries.get(home_team, TeamInjury())
    away_inj = enrichments.injuries.get(away_team, TeamInjury())
    live = enrichments.live_states.get(match_key(match), LiveState())

    result_market = dict(prediction["result"])
    binary_markets = {key: dict(value) for key, value in prediction["binary_markets"].items()}

    result_logs = {key: math.log(max(value, 1e-9)) for key, value in dict(result_market["probabilities"]).items()}
    binary_logs = {
        key: {
            choice: math.log(max(value, 1e-9))
            for choice, value in dict(market["probabilities"]).items()
        }
        for key, market in binary_markets.items()
    }
    result_reasons: dict[str, list[tuple[str, float]]] = {"H": [], "D": [], "A": []}
    binary_reasons: dict[str, dict[str, list[tuple[str, float]]]] = {
        key: {"yes": [], "no": []} for key in binary_markets
    }

    xg_edge = (home_xg.xg_for_5 - home_xg.xg_against_5) - (away_xg.xg_for_5 - away_xg.xg_against_5)
    goals_edge = (home_xg.goals_for_5 - home_xg.goals_against_5) - (away_xg.goals_for_5 - away_xg.goals_against_5)
    cards_edge = away_xg.cards_5 - home_xg.cards_5
    home_attack_total = home_xg.xg_for_5 + away_xg.xg_against_5
    away_attack_total = away_xg.xg_for_5 + home_xg.xg_against_5
    injury_edge = away_inj.severity - home_inj.severity

    def push_binary(market: str, effect: float, reason: str) -> None:
        binary_logs[market]["yes"] += effect
        binary_logs[market]["no"] -= effect
        binary_reasons[market]["yes"].append((reason, effect))
        binary_reasons[market]["no"].append((reason, -effect))

    if any((home_xg.xg_for_5, away_xg.xg_for_5, home_xg.xg_against_5, away_xg.xg_against_5)):
        effect = (0.32 * xg_edge + 0.10 * goals_edge + 0.03 * cards_edge) * adjustment_scale
        result_logs["H"] += effect
        result_logs["A"] -= effect
        result_logs["D"] -= abs(effect) * 0.12
        result_reasons["H"].append(("team xG form edge", effect))
        result_reasons["A"].append(("team xG form edge", -effect))

        total_attack = home_attack_total + away_attack_total
        push_binary("over_1_5", 0.10 * (total_attack - 2.2), "team attacking xG trend")
        push_binary("over_2_5", 0.12 * (total_attack - 2.6), "team attacking xG trend")
        push_binary("over_3_5", 0.14 * (total_attack - 3.0), "team attacking xG trend")
        push_binary("btts_yes", 0.10 * ((home_xg.xg_for_5 + away_xg.xg_for_5) - 2.4), "both attacks creating xG")
        push_binary("home_scores", 0.18 * (home_attack_total - 1.2), "home attacking xG trend")
        push_binary("away_scores", 0.18 * (away_attack_total - 1.0), "away attacking xG trend")
        push_binary("home_over_1_5", 0.22 * (home_attack_total - 1.5), "home multi-goal xG trend")
        push_binary("away_over_1_5", 0.22 * (away_attack_total - 1.3), "away multi-goal xG trend")

    if any((home_inj.players_out, away_inj.players_out, home_inj.impact_absent_xi, away_inj.impact_absent_xi)):
        injury_effect = (0.28 * injury_edge ) * adjustment_scale
        result_logs["H"] += injury_effect
        result_logs["A"] -= injury_effect
        result_logs["D"] -= abs(injury_effect) * 0.08
        result_reasons["H"].append(("injury availability edge", injury_effect))
        result_reasons["A"].append(("injury availability edge", -injury_effect))

        total_injury_drag = -0.05 * (home_inj.severity + away_inj.severity)
        push_binary("over_1_5", total_injury_drag * 0.8, "injury availability drag")
        push_binary("over_2_5", total_injury_drag, "injury availability drag")
        push_binary("over_3_5", total_injury_drag * 1.2, "injury availability drag")
        push_binary("btts_yes", total_injury_drag * 0.8, "injury availability drag")
        push_binary("home_scores", -0.14 * home_inj.severity + 0.10 * away_inj.severity, "injury availability edge")
        push_binary("away_scores", -0.14 * away_inj.severity + 0.10 * home_inj.severity, "injury availability edge")
        push_binary("home_over_1_5", -0.18 * home_inj.severity + 0.08 * away_inj.severity, "injury availability edge")
        push_binary("away_over_1_5", -0.18 * away_inj.severity + 0.08 * home_inj.severity, "injury availability edge")

    if any(
        (
            live.minute,
            live.home_goals,
            live.away_goals,
            live.home_reds,
            live.away_reds,
            live.home_yellows,
            live.away_yellows,
            live.home_xg,
            live.away_xg,
        )
    ):
        time_weight = min(max(live.minute / 90.0, 0.0), 1.0)
        score_diff = live.home_goals - live.away_goals
        red_diff = live.away_reds - live.home_reds
        yellow_diff = live.away_yellows - live.home_yellows
        live_xg_edge = live.home_xg - live.away_xg
        live_result_effect = ((1.80 * score_diff * max(time_weight, 0.25)) + (0.70 * red_diff) + (0.08 * yellow_diff) + (0.18 * live_xg_edge)) * adjustment_scale
        result_logs["H"] += live_result_effect
        result_logs["A"] -= live_result_effect
        if score_diff == 0:
            draw_boost = 0.70 * time_weight - 0.20 * abs(live_xg_edge)
            result_logs["D"] += draw_boost
            result_reasons["D"].append(("level score late in the match", draw_boost))
        else:
            result_logs["D"] -= 0.75 * abs(score_diff) * max(time_weight, 0.35)
        result_reasons["H"].append(("live score and card state", live_result_effect))
        result_reasons["A"].append(("live score and card state", -live_result_effect))

        live_total_goals = live.home_goals + live.away_goals
        live_total_xg = live.home_xg + live.away_xg
        push_binary("over_1_5", 0.60 * (live_total_goals - 0.7) + 0.16 * (live_total_xg - 1.0), "live goals, cards, and xG")
        push_binary("over_2_5", 0.55 * (live_total_goals - 1.2) + 0.22 * (live_total_xg - 1.3) - 0.18 * max((75 - live.minute) / 75.0, 0.0), "live goals, cards, and xG")
        push_binary("over_3_5", 0.58 * (live_total_goals - 1.8) + 0.24 * (live_total_xg - 1.8) - 0.22 * max((80 - live.minute) / 80.0, 0.0), "live goals, cards, and xG")
        push_binary("btts_yes", 0.40 * min(live.home_goals, 1) + 0.40 * min(live.away_goals, 1) + 0.20 * (live_total_xg - 1.2), "live goals, cards, and xG")
        push_binary("home_scores", 0.90 * min(live.home_goals, 1) + 0.25 * (live.home_xg - 0.6) + 0.25 * red_diff, "live score and xG")
        push_binary("away_scores", 0.90 * min(live.away_goals, 1) - 0.25 * red_diff + 0.25 * (live.away_xg - 0.5), "live score and xG")
        push_binary("home_over_1_5", 0.95 * max(live.home_goals - 0.6, 0.0) + 0.22 * (live.home_xg - 0.9) + 0.22 * red_diff, "live score and xG")
        push_binary("away_over_1_5", 0.95 * max(live.away_goals - 0.6, 0.0) - 0.22 * red_diff + 0.22 * (live.away_xg - 0.8), "live score and xG")

    new_result_probs = _softmax(result_logs)
    result_sorted = sorted(new_result_probs.items(), key=lambda item: item[1], reverse=True)
    result_pick, result_top = result_sorted[0]
    result_market["probabilities"] = new_result_probs
    result_market["pick"] = result_pick
    result_market["pick_probability"] = result_top
    result_market["confidence"] = max(0.0, result_top - result_sorted[1][1])
    result_market["reasons"] = _rank_reasons(result_reasons[result_pick], result_pick) + list(result_market["reasons"])[:2]

    adjusted_binary = {}
    for market_name, market in binary_markets.items():
        probs = _softmax(binary_logs[market_name])
        pick = "yes" if probs["yes"] >= probs["no"] else "no"
        adjusted_market = dict(market)
        adjusted_market["probabilities"] = probs
        adjusted_market["pick"] = pick
        adjusted_market["pick_probability"] = probs[pick]
        adjusted_market["confidence"] = abs(probs["yes"] - probs["no"])
        adjusted_market["reasons"] = _rank_reasons(binary_reasons[market_name][pick], market["name"] if pick == "yes" else f"not {market['name']}") + list(market["reasons"])[:2]
        adjusted_binary[market_name] = adjusted_market

    return {"result": result_market, "binary_markets": adjusted_binary}
