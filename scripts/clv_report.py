#!/usr/bin/env python3
"""
Closing-line value (CLV) report for the bets predict.py logged.

For each logged bet it finds the match in data/club/top5 (refresh those files
after the games) and reports:
  - CLV: how much better the price you could take was than the closing price.
    Fair closing probability comes from the margin-free average closing odds
    (AvgCH/AvgCD/AvgCA). CLV = bet_odds * fair_close_prob - 1.
    Consistently positive CLV is the quickest reliable sign of a real edge;
    profit over a few hundred bets is mostly noise.
  - Result and flat-stake profit at the best price.

When football-data.co.uk has not published closing odds (or the result) yet,
the closing price falls back to the last pre-kick-off snapshot that
scripts/odds_snapshot.py saved from The Odds API (data/club/odds_closing.csv),
so CLV is available as soon as a match kicks off. P/L still waits for the result.

Usage:  python scripts/clv_report.py [--bet-log data/club/bet_log.csv] [--snapshots data/club/odds_closing.csv]
"""
from __future__ import annotations
import os
import sys
import csv
import argparse
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from football_predictor.data import CLUB_DATA_DIR, canonical_team_name, league_result_files, _open_csv_text


def closing_lookup() -> dict:
    """(date, home, away) -> {'result': H/D/A, 'close': {H,D,A}} from football-data files."""
    out = {}
    for path in league_result_files():
        for r in csv.DictReader(_open_csv_text(path)):
            if not r.get("HomeTeam") or r.get("FTR") not in ("H", "D", "A"):
                continue
            try:
                close = {c: float(r[f"AvgC{c}"]) for c in "HDA"}
            except (KeyError, ValueError):
                close = None  # result known, closing odds not (yet) in the file
            try:
                close_ou = {"O25": float(r["AvgC>2.5"]), "U25": float(r["AvgC<2.5"])}
            except (KeyError, ValueError):
                close_ou = None
            over = int(r["FTHG"]) + int(r["FTAG"]) > 2
            d = None
            for fmt in ("%d/%m/%Y", "%d/%m/%y"):
                try:
                    d = datetime.strptime(r["Date"], fmt).strftime("%Y-%m-%d")
                    break
                except ValueError:
                    continue
            if d is None:
                continue
            out[(d, canonical_team_name(r["HomeTeam"]), canonical_team_name(r["AwayTeam"]))] = {
                "result": r["FTR"], "close": close,
                "close_ou": close_ou, "ou_result": "O25" if over else "U25"}
    return out


def snapshot_lookup(path: str) -> dict:
    """(date, home, away) -> closing prices from odds_snapshot.py, for matches already kicked off."""
    out = {}
    if not os.path.exists(path):
        return out
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    for r in csv.DictReader(open(path, newline="")):
        try:
            if datetime.strptime(r["kickoff_utc"], "%Y-%m-%dT%H:%M:%SZ") > now:
                continue  # not kicked off: the snapshot is not the close yet
            close = {c: float(r[f"avg_{c}"]) for c in "HDA"}
        except (KeyError, ValueError):
            continue
        try:
            close_ou = {"O25": float(r["avg_O25"]), "U25": float(r["avg_U25"])}
        except (KeyError, ValueError):
            close_ou = None
        out[(r["date"], r["home"], r["away"])] = {"close": close, "close_ou": close_ou,
                                                  "mins": r.get("minutes_before_kickoff", "")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bet-log", default=f"{CLUB_DATA_DIR}/bet_log.csv")
    ap.add_argument("--snapshots", default=f"{CLUB_DATA_DIR}/odds_closing.csv",
                    help="pre-kick-off odds saved by scripts/odds_snapshot.py (fallback closing prices)")
    args = ap.parse_args()
    if not os.path.exists(args.bet_log):
        print(f"No bet log at {args.bet_log} - run predict.py on upcoming fixtures first.")
        return
    bets = list(csv.DictReader(open(args.bet_log, newline="")))
    lookup = closing_lookup()
    snaps = snapshot_lookup(args.snapshots)

    pending = []
    print(f"{'Date':10} {'Match':38} {'Pick':4} {'Odds':>5} {'Close':>5} {'CLV':>7}  Result   P/L   close from")
    tot_clv, n_clv, tot_pl, n_pl = 0.0, 0, 0.0, 0
    for b in bets:
        k = (b["date"], b["home"], b["away"])
        hit, snap = lookup.get(k), snaps.get(k)
        sel, odds = b["selection"], float(b["best_odds"])
        ou = sel in ("O25", "U25")  # over/under 2.5 goals
        close, source = None, ""
        if hit and hit["close_ou" if ou else "close"]:
            close, source = hit["close_ou" if ou else "close"], "football-data"
        elif snap and snap["close_ou" if ou else "close"]:
            close, source = snap["close_ou" if ou else "close"], f"snapshot {snap['mins']} min before"
        if close is None:
            pending.append(b)
            continue
        fair = (1 / close[sel]) / sum(1 / v for v in close.values())
        clv = odds * fair - 1
        tot_clv += clv; n_clv += 1
        if hit:
            won = (hit["ou_result"] if ou else hit["result"]) == sel
            pl = odds - 1 if won else -1.0
            tot_pl += pl; n_pl += 1
            res = f"{'won ' if won else 'lost'}  {pl:+5.2f}"
        else:
            res = "  ?      -  "
        print(f"{b['date']:10} {b['home'] + ' v ' + b['away']:38} {sel:4} {odds:5.2f} {close[sel]:5.2f} {clv:+7.1%}  {res}  {source}")
    if n_clv:
        print(f"\nBets with a closing price: {n_clv}   average CLV {tot_clv / n_clv:+.2%}")
        if n_pl:
            print(f"Settled bets: {n_pl}   P/L {tot_pl:+.2f} units (ROI {tot_pl / n_pl:+.1%})")
        print("Judge the model by average CLV over 100+ bets; ROI needs many hundreds of bets to mean anything.")
    if pending:
        print(f"\n{len(pending)} bet(s) with no closing price yet - refresh data/club/top5 after the games, "
              "or run scripts/odds_snapshot.py before kick-off next time.")


if __name__ == "__main__":
    main()
