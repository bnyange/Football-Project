#!/usr/bin/env python3
"""
Save pre-kick-off odds from The Odds API, for closing-line value.

Each run fetches current prices for upcoming matches and updates one row per
match in data/club/odds_closing.csv. Only matches that have not kicked off
are updated, so the row left after kick-off is the last snapshot before it:
run this shortly before kick-off (or every 30-60 min on matchdays, e.g. from
cron) and that row is a close approximation of the closing line.
scripts/clv_report.py uses it whenever football-data.co.uk has not published
its closing odds yet.

Usage:
  export ODDS_API_KEY=...                       # free key: https://the-odds-api.com
  python scripts/odds_snapshot.py --check       # confirm sport keys and quota (free)
  python scripts/odds_snapshot.py               # leagues with fixtures in the fixture file
  python scripts/odds_snapshot.py --leagues E0 SP1 --btts

Quota: (markets x regions) credits per league per run - 4 with the defaults.
--btts adds a per-event request (regions credits each) for matches kicking off
within --btts-hours; bookmaker coverage of that market may be thin.
"""
from __future__ import annotations
import argparse
import csv
import os
import sys
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from football_predictor import odds_api
from football_predictor.data import CLUB_DATA_DIR, canonical_team_name, load_dataset

FIELDS = ["date", "league", "home", "away", "kickoff_utc", "snapshot_utc", "minutes_before_kickoff",
          "n_books", "avg_H", "avg_D", "avg_A", "best_H", "best_D", "best_A",
          "avg_O25", "avg_U25", "avg_BTTS_Y", "avg_BTTS_N", "event_id"]


def load_rows(path):
    if not os.path.exists(path):
        return {}
    return {(r["date"], r["home"], r["away"]): r for r in csv.DictReader(open(path, newline=""))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leagues", nargs="*", default=None,
                    help="league codes (default: those in --fixtures, else all ten)")
    ap.add_argument("--fixtures", default=f"{CLUB_DATA_DIR}/fixtures_live.csv",
                    help="football-data fixture file, used to name teams as predict.py does")
    ap.add_argument("--regions", default="uk,eu")
    ap.add_argument("--out", default=f"{CLUB_DATA_DIR}/odds_closing.csv")
    ap.add_argument("--btts", action="store_true", help="also fetch both-teams-to-score odds (per-event, extra credits)")
    ap.add_argument("--btts-hours", type=float, default=3.0, help="only fetch btts for matches kicking off within this many hours")
    ap.add_argument("--check", action="store_true", help="list sport keys and quota, fetch no odds")
    args = ap.parse_args()

    key = odds_api.api_key()
    if not key:
        sys.exit("Set ODDS_API_KEY first (free key: https://the-odds-api.com).")

    if args.check:
        sports = {s["key"]: s for s in odds_api.list_sports(key)}
        for code, sk in odds_api.SPORT_KEYS.items():
            s = sports.get(sk)
            print(f"{code:4} {sk:34} {'OK  ' + s['title'] if s else 'NOT FOUND - fix SPORT_KEYS in football_predictor/odds_api.py'}"
                  f"{'' if not s or s.get('active') else ' (not active now)'}")
        _, quota = odds_api._get("/sports", key)
        print(f"Quota: used {quota.get('used')}, remaining {quota.get('remaining')}")
        return

    fixtures = load_dataset(args.fixtures) if os.path.exists(args.fixtures) else []
    codes = args.leagues or sorted({f.league_code for f in fixtures if f.league_code in odds_api.SPORT_KEYS}) \
        or list(odds_api.SPORT_KEYS)
    events, quota = odds_api.fetch_odds(codes, key, regions=args.regions,
                                        snapshot_dir=f"{CLUB_DATA_DIR}/odds_snapshots")
    by_event = {ev["id"]: names for names, ev in odds_api.match_events(fixtures, events).items()}

    now = datetime.now(timezone.utc)
    rows = load_rows(args.out)
    updated = 0
    for code, evs in events.items():
        for ev in evs:
            if not odds_api.is_pre_kickoff(ev, now):
                continue  # in play: keep the last pre-kick-off snapshot
            kick = odds_api.parse_time(ev["commence_time"])
            summary = odds_api.summarise_event(ev)
            if args.btts and kick - now <= timedelta(hours=args.btts_hours):
                try:
                    ev_btts, quota = odds_api.fetch_event_market(code, ev["id"], "btts", key, regions=args.regions)
                    summary.update(odds_api.summarise_event(ev_btts))
                except Exception as e:
                    print(f"  btts not available for {ev['home_team']} v {ev['away_team']}: {e}")
            home, away = by_event.get(ev["id"], (canonical_team_name(ev["home_team"]),
                                                 canonical_team_name(ev["away_team"])))
            date = kick.astimezone(timezone.utc).strftime("%Y-%m-%d")
            fx = next((f for f in fixtures if (f.home_team, f.away_team) == (home, away)), None)
            if fx is not None:
                date = fx.date.strftime("%Y-%m-%d")  # same date key predict.py logs bets under
            get = lambda sel, k: f"{summary[sel][k]:.3f}" if sel in summary else ""
            rows[(date, home, away)] = {
                "date": date, "league": code, "home": home, "away": away,
                "kickoff_utc": kick.strftime("%Y-%m-%dT%H:%M:%SZ"), "snapshot_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "minutes_before_kickoff": int((kick - now).total_seconds() // 60),
                "n_books": max((v["n"] for v in summary.values()), default=0),
                **{f"avg_{s}": get(s, "avg") for s in ("H", "D", "A", "O25", "U25", "BTTS_Y", "BTTS_N")},
                **{f"best_{s}": get(s, "best") for s in ("H", "D", "A")},
                "event_id": ev["id"],
            }
            updated += 1

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda r: (r["kickoff_utc"], r["league"])))
    print(f"Updated {updated} pre-kick-off match(es) in {args.out} "
          f"(credits used {quota.get('used')}, remaining {quota.get('remaining')}).")


if __name__ == "__main__":
    main()
