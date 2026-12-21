"""Offline checks for football_predictor/scorers.py on a small synthetic history."""
from datetime import datetime, timedelta

import pandas as pd

from football_predictor import scorers


def _history(n_matches=12):
    rows = []
    players = [  # id, name, pos, minutes, shots, on target, np goals every k matches, pens
        ("1", "Striker", "CF", 85, 4, 2, 2, 1),
        ("2", "Winger", "RW", 80, 2, 1, 4, 0),
        ("3", "Mid", "CM", 90, 1, 0, 0, 0),
        ("4", "Back", "CB", 90, 0, 0, 0, 0),
        ("5", "Keeper", "G", 90, 0, 0, 0, 0),
    ]
    for k in range(n_matches):
        d = datetime(2026, 9, 1) + timedelta(days=7 * k)
        for pid, name, pos, mins, sh, sot, every, pens in players:
            g = 1 if every and k % every == 0 else 0
            rows.append(dict(date=d, league="eng.1", event_id=f"e{k}", status="post", team="Test FC",
                             opponent="Other", home_away="home", player_id=pid, player=name, position=pos,
                             started=1, minutes=mins, goals=g + (1 if pens and k % 6 == 0 else 0),
                             penalty_goals=1 if pens and k % 6 == 0 else 0,
                             penalty_attempts=1 if pens and k % 6 == 0 else 0,
                             own_goals=0, shots=sh, shots_on_target=sot))
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_shares_sum_to_team_lambda_and_order_is_sensible():
    df = _history()
    idx = scorers.TeamIndex.build(df)
    ratings = scorers.rate_players(idx, "Test FC", datetime(2027, 1, 1))
    preds = scorers.scorer_probabilities(ratings, 1.8, "eng.1", idx)
    names = [r.player for r, _, _ in preds]
    assert names[0] == "Striker" and names[-1] == "Keeper"
    total_mu = sum(mu for _, mu, _ in preds)
    # everything but opponents' own goals is shared out (taker plays ~85 of 90 min)
    assert 1.8 * (1 - scorers.OWN_GOAL_FRAC) * 0.95 < total_mu <= 1.8 * (1 - scorers.OWN_GOAL_FRAC) + 1e-9
    assert all(0 <= p < 1 for _, _, p in preds)


def test_penalties_go_to_the_taker_and_lineup_overrides_minutes():
    df = _history()
    idx = scorers.TeamIndex.build(df)
    r = scorers.rate_players(idx, "Test FC", datetime(2027, 1, 1))
    with_pens = {x.player: mu for x, mu, _ in scorers.scorer_probabilities(r, 1.5, "eng.1", idx)}
    r2 = scorers.apply_lineup(scorers.rate_players(idx, "Test FC", datetime(2027, 1, 1)),
                              {"2": "starter", "3": "starter", "4": "starter", "5": "starter"})
    benched = {x.player for x, _, _ in scorers.scorer_probabilities(r2, 1.5, "eng.1", idx)}
    assert "Striker" not in benched  # not in the confirmed XI -> not listed
    assert with_pens["Striker"] > with_pens["Winger"]


def test_no_future_data_is_used():
    df = _history()
    idx = scorers.TeamIndex.build(df)
    early = scorers.rate_players(idx, "Test FC", datetime(2026, 9, 1))  # before the first match
    assert early == []


def test_reserve_sides_and_espn_spellings():
    from football_predictor.odds_api import name_similarity as sim
    assert sim("Celta B", "Celta Vigo") == 0.0 and sim("Sociedad B", "Real Sociedad") == 0.0
    for ours, espn in [("Celta B", "RC Celta Fortuna"), ("Sociedad B", "Real Sociedad II"),
                       ("Inter", "Internazionale"), ("FC Koln", "FC Cologne")]:
        assert sim(ours, espn) >= 0.75, (ours, espn)


def test_blank_position_is_tolerated():
    assert scorers.pos_group(float("nan")) is None
