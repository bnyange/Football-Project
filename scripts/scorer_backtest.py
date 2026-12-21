#!/usr/bin/env python3
"""
Out-of-sample test of the anytime-goalscorer model (football_predictor/scorers.py).

For every match in the test window, players are rated only from earlier
matches, and each team's expected goals come from that match's pre-kick-off
bookmaker odds (1X2 + over/under 2.5, margin removed, solved for two Poisson
means), so nothing from the match itself leaks in. It is scored twice: the day
before (no lineup) and with the starting XI known, as an hour before kick-off.

Reports log loss, Brier score, calibration by probability band and how often
each team's top-rated player scored, against a baseline that shares goals by
past goals only. --tune grid-searches the threat weights on the tuning window
and reports the best setting on the later test window.

Usage:  python scripts/scorer_backtest.py [--tune] [--tune-start 2026-01-01 --test-start 2026-07-01]
"""
from __future__ import annotations
import argparse
import csv
import itertools
import math
import os
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np
from scipy.stats import poisson

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from football_predictor import scorers
from football_predictor.data import CLUB_DATA_DIR, _open_csv_text
from football_predictor.odds_api import name_similarity

FD_OF = {v: k for k, v in scorers.ESPN_CODES.items()}

# ---------------------------------------------------------------- market lambdas
_GRID = np.arange(0.15, 4.01, 0.05)
_G = np.arange(0, 11)


def _grid_table():
    ph = poisson.pmf(_G[None, :], _GRID[:, None])  # [lam, goals]
    joint = np.einsum("ix,jy->ijxy", ph, ph)  # P(home=x, away=y | lam_i, lam_j)
    X, Y = np.meshgrid(_G, _G, indexing="ij")
    pH = (joint * (X > Y)).sum((2, 3))
    pA = (joint * (X < Y)).sum((2, 3))
    pO = (joint * ((X + Y) > 2)).sum((2, 3))
    return pH, pA, pO


def market_lambdas(table, h, d, a, o, u):
    inv = np.array([1 / h, 1 / d, 1 / a]); inv /= inv.sum()
    io = np.array([1 / o, 1 / u]); io /= io.sum()
    pH, pA, pO = table
    err = (pH - inv[0]) ** 2 + (pA - inv[2]) ** 2 + (pO - io[0]) ** 2
    i, j = np.unravel_index(np.argmin(err), err.shape)
    return float(_GRID[i]), float(_GRID[j])


def load_odds():
    """(fd league, date, home, away) -> (AvgH, AvgD, AvgA, Avg>2.5, Avg<2.5)."""
    out = defaultdict(list)
    for sub in ("top5", "lower"):
        for path in sorted(__import__("glob").glob(f"{CLUB_DATA_DIR}/{sub}/*/*.csv")):
            if not any(s in path for s in ("2526", "2627")):
                continue
            for r in csv.DictReader(_open_csv_text(path)):
                try:
                    d = datetime.strptime(r["Date"], "%d/%m/%Y")
                    vals = tuple(float(r[k]) for k in ("AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"))
                except (KeyError, ValueError):
                    continue
                out[r["Div"]].append((d, r["HomeTeam"], r["AwayTeam"], vals))
    return out


def find_odds(odds, fd, date, home, away):
    best, score = None, 0.0
    for d, h, a, vals in odds.get(fd, []):
        if abs((d - date).days) > 1:
            continue
        s = name_similarity(h, home) + name_similarity(a, away)
        if s > score and min(name_similarity(h, home), name_similarity(a, away)) >= 0.6:
            best, score = vals, s
    return best


# ---------------------------------------------------------------- evaluation
def build_cases(df, index, matches, lambdas, half_life):
    """One case per team-match: pre-match ratings plus what happened."""
    events = {eid: g for eid, g in df.groupby("event_id")}
    cases = []
    for eid, date, lg in matches:
        for team, actual in events[eid].groupby("team"):
            ratings = scorers.rate_players(index, team, date, half_life=half_life)
            if not ratings:
                continue
            cases.append(dict(
                lg=lg, lam=lambdas[(eid, team)], ratings=ratings, exp=[r.exp_minutes for r in ratings],
                goals=dict(zip(actual["player_id"], actual["goals"])),
                lineup={pid: ("starter" if st else "sub") for pid, st in zip(actual["player_id"], actual["started"])}))
    return cases


def predict_case(c, index, w, prior, use_lineup):
    for r, m in zip(c["ratings"], c["exp"]):
        r.threat90, r.exp_minutes = scorers.threat_per90(r.comps, r.pos, w, prior), m
    if use_lineup:
        # Starting XI only: which substitutes came on is not known beforehand,
        # so everyone else keeps a bench player's minutes only if he played recently.
        for r, m in zip(c["ratings"], c["exp"]):
            starts = c["lineup"].get(r.player_id) == "starter"
            r.exp_minutes = (90.0 if r.pos == "G" else 80.0) if starts else (12.0 if m > 1 and r.pos != "G" else 0.0)
    return scorers.scorer_probabilities(c["ratings"], c["lam"], c["lg"], index)


def evaluate(index, cases, w, prior, label, use_lineup=False):
    ll = br = 0.0
    n = top_hit = top_n = goals_total = goals_cov = 0
    bands = defaultdict(lambda: [0, 0.0, 0])
    for c in cases:
        preds = predict_case(c, index, w, prior, use_lineup)
        if not preds:
            continue
        goals_total += sum(c["goals"].values())
        for r, _, p in preds:
            g = c["goals"].get(r.player_id, 0)
            y, p = g > 0, min(max(p, 1e-4), 1 - 1e-4)
            goals_cov += g
            ll -= math.log(p if y else 1 - p)
            br += (p - y) ** 2
            n += 1
            b = next(x for x in (0.05, 0.10, 0.20, 0.30, 0.45, 1.01) if p < x)
            bands[b][0] += 1; bands[b][1] += p; bands[b][2] += y
        top_n += 1
        top_hit += c["goals"].get(preds[0][0].player_id, 0) > 0
    return dict(label=label, n=n, ll=ll / max(n, 1), brier=br / max(n, 1), top=top_hit / max(top_n, 1),
                top_n=top_n, bands=dict(bands), coverage=goals_cov / max(goals_total, 1))


def report(res):
    print(f"\n== {res['label']}: {res['n']} player-matches, {res['top_n']} team-matches")
    print(f"log loss {res['ll']:.4f}   Brier {res['brier']:.4f}")
    print(f"team's top-rated player scored: {res['top']:.1%}   goals scored by players the model listed: {res['coverage']:.1%}")
    print("calibration (predicted band: players, avg predicted, actual scored)")
    lo = 0.0
    for b in sorted(res["bands"]):
        k, sp, y = res["bands"][b]
        print(f"  {lo:4.0%}-{min(b, 1):4.0%}: {k:6d}  predicted {sp / k:5.1%}  actual {y / k:5.1%}")
        lo = b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--tune-start", default="2026-01-01")
    ap.add_argument("--test-start", default="2026-07-01")
    ap.add_argument("--leagues", nargs="*", default=None, help="ESPN codes, e.g. eng.1 esp.2 (default all)")
    args = ap.parse_args()

    df = scorers.load_player_matches()
    if df.empty:
        sys.exit("No player data - run scripts/download_espn_players.py first.")
    if args.leagues:
        df = df[df["league"].isin(args.leagues)]
    index = scorers.TeamIndex.build(df)
    odds, table = load_odds(), _grid_table()

    ev = df[["event_id", "date", "league", "team", "home_away"]].drop_duplicates(["event_id", "team"])
    lambdas, matches = {}, []
    tune_start, test_start = pd_ts(args.tune_start), pd_ts(args.test_start)
    for eid, g in ev.groupby("event_id"):
        if len(g) != 2 or g["date"].iloc[0] < tune_start:
            continue
        home = g[g["home_away"] == "home"]["team"]
        away = g[g["home_away"] == "away"]["team"]
        if home.empty or away.empty:
            continue
        date, lg = g["date"].iloc[0].to_pydatetime(), g["league"].iloc[0]
        vals = find_odds(odds, FD_OF.get(lg), date, home.iloc[0], away.iloc[0])
        if not vals:
            continue
        lh, la = market_lambdas(table, *vals)
        lambdas[(eid, home.iloc[0])], lambdas[(eid, away.iloc[0])] = lh, la
        matches.append((eid, date, lg))
    tune = [m for m in matches if m[1] < test_start.to_pydatetime()]
    test = [m for m in matches if m[1] >= test_start.to_pydatetime()]
    print(f"matches with pre-match odds: tuning window {len(tune)}, test window {len(test)}")

    w, hl, prior = (scorers.W_NPG, scorers.W_SOT, scorers.W_OFF), scorers.HALF_LIFE, scorers.PRIOR_MATCHES
    if args.tune:
        best = None
        for h in (6, 10, 20, 40):
            cases = build_cases(df, index, tune, lambdas, h)
            for wn, ws, wo, k in itertools.product((0.0, 0.15, 0.30, 0.50), (0.10, 0.20, 0.30),
                                                   (0.0, 0.04, 0.08), (1.0, 2.0, 4.0, 8.0)):
                r = evaluate(index, cases, (wn, ws, wo), k, "tune")
                if best is None or r["ll"] < best[0]:
                    best = (r["ll"], (wn, ws, wo), h, k)
            print(f"  half-life {h}: best so far log loss {best[0]:.5f} weights {best[1]} half-life {best[2]} prior {best[3]}", flush=True)
        _, w, hl, prior = best
    print(f"settings: weights {w}, half-life {hl}, prior matches {prior}")
    cases = build_cases(df, index, test, lambdas, hl)
    report(evaluate(index, cases, w, prior, "TEST, day before (no lineup)"))
    report(evaluate(index, cases, (1.0, 0.0, 0.0), prior, "TEST, baseline: past goals only, no shots"))
    report(evaluate(index, cases, w, prior, "TEST, starting XI known", use_lineup=True))


def pd_ts(s):
    import pandas as pd
    return pd.Timestamp(s)


if __name__ == "__main__":
    main()
