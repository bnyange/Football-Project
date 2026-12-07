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

Usage:  python scripts/clv_report.py [--bet-log data/club/bet_log.csv]
"""
from __future__ import annotations
import os
import sys
import csv
import argparse
from datetime import datetime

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
                continue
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bet-log", default=f"{CLUB_DATA_DIR}/bet_log.csv")
    args = ap.parse_args()
    if not os.path.exists(args.bet_log):
        print(f"No bet log at {args.bet_log} - run predict.py on upcoming fixtures first.")
        return
    bets = list(csv.DictReader(open(args.bet_log, newline="")))
    lookup = closing_lookup()

    settled, pending = [], []
    for b in bets:
        hit = lookup.get((b["date"], b["home"], b["away"]))
        (settled if hit else pending).append((b, hit))

    print(f"{'Date':10} {'Match':38} {'Pick':4} {'Odds':>5} {'Close':>5} {'CLV':>7}  Result   P/L")
    tot_clv, tot_pl, n = 0.0, 0.0, 0
    for b, hit in settled:
        sel, odds = b["selection"], float(b["best_odds"])
        if sel in ("O25", "U25"):  # over/under 2.5 goals
            close, won = hit["close_ou"], hit["ou_result"] == sel
            if close is None:
                pending.append((b, hit)); continue
        else:
            close, won = hit["close"], hit["result"] == sel
        fair = (1 / close[sel]) / sum(1 / v for v in close.values())
        clv = odds * fair - 1
        pl = odds - 1 if won else -1.0
        tot_clv += clv; tot_pl += pl; n += 1
        print(f"{b['date']:10} {b['home'] + ' v ' + b['away']:38} {sel:4} {odds:5.2f} {close[sel]:5.2f} {clv:+7.1%}  {'won ' if won else 'lost'}  {pl:+5.2f}")
    if n:
        print(f"\nSettled bets: {n}   average CLV {tot_clv / n:+.2%}   P/L {tot_pl:+.2f} units (ROI {tot_pl / n:+.1%})")
        print("Judge the model by average CLV over 100+ bets; ROI needs many hundreds of bets to mean anything.")
    if pending:
        print(f"\n{len(pending)} bet(s) not settled yet (match not in the downloaded results - refresh data/club/top5 after the games).")


if __name__ == "__main__":
    main()
