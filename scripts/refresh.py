#!/usr/bin/env python3
"""
Refresh everything predict.py needs, in one go:
  1. season results and the fixture list from football-data.co.uk
  2. this season's player-match data from ESPN (cached: only new games are fetched)
  3. finished games football-data has not published yet are filled in from
     ESPN (score, shots, shots on target), with pre-match odds from the
     fixture list when it has them. The official rows replace these on a later run.

Usage:  python scripts/refresh.py [--skip-players]
Old season files are kept in data/club/backup/.
"""
from __future__ import annotations
import argparse
import csv
import io
import os
import shutil
import subprocess
import sys
from datetime import datetime

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from football_predictor.data import CLUB_DATA_DIR, LOWER_DIVISION_CODES, TOP5_CODES
from football_predictor.odds_api import name_similarity
from football_predictor.scorers import PLAYERS_DIR

BASE = "https://football-data.co.uk"


def read_rows(text: str) -> tuple[list[str], list[dict]]:
    rd = csv.DictReader(io.StringIO(text.lstrip("\ufeff"), newline=""))
    rows = [r for r in rd if r.get("HomeTeam")]
    return list(rd.fieldnames or []), rows


def fetch(path: str) -> str:
    r = requests.get(f"{BASE}/{path}", headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    text = r.content.decode("utf-8-sig", errors="replace")
    if "HomeTeam" not in text[:2000]:
        raise ValueError(f"{path}: not a results file")
    return text


def fill_from_espn(code: str, season: int, header: list[str], rows: list[dict], odds: dict) -> list[dict]:
    """Finished ESPN games missing from `rows`, as football-data-style rows."""
    path = f"{PLAYERS_DIR}/{code}/{season}.csv"
    if not os.path.exists(path):
        return []
    df = pd.read_csv(path)
    df = df[df["status"] == "post"]
    ours = {r["HomeTeam"] for r in rows} | {r["AwayTeam"] for r in rows}
    names = {}
    for e in df["team"].unique():
        best = max(ours, key=lambda o: name_similarity(o, e))
        if name_similarity(best, e) >= 0.75:
            names[e] = best
    have = {(r["HomeTeam"], r["AwayTeam"]) for r in rows}  # each pairing is played once per season
    new = []
    for _, g in df.groupby("event_id"):
        h, a = g[g["home_away"] == "home"], g[g["home_away"] == "away"]
        if h.empty or a.empty:
            continue
        ht, at = names.get(h["team"].iloc[0]), names.get(a["team"].iloc[0])
        if not ht or not at:
            print(f"  ! {code}: no name match for {h['team'].iloc[0]} v {a['team'].iloc[0]} - skipped")
            continue
        if (ht, at) in have:
            continue
        hg, ag = int(h["team_score"].iloc[0]), int(a["team_score"].iloc[0])
        r = dict(odds.get((ht, at), {}))
        r.update(Div=code, Date=datetime.fromisoformat(h["date"].iloc[0]).strftime("%d/%m/%Y"), HomeTeam=ht, AwayTeam=at,
                 FTHG=hg, FTAG=ag, FTR="H" if hg > ag else "A" if ag > hg else "D",
                 HS=int(h["shots"].sum()), AS=int(a["shots"].sum()),
                 HST=int(h["shots_on_target"].sum()), AST=int(a["shots_on_target"].sum()))
        new.append({k: r.get(k, "") for k in header})
    return sorted(new, key=lambda r: datetime.strptime(r["Date"], "%d/%m/%Y"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-players", action="store_true", help="do not fetch new ESPN player data")
    args = ap.parse_args()
    now = datetime.now()
    season = now.year if now.month >= 7 else now.year - 1
    tag = f"{season % 100:02d}{(season + 1) % 100:02d}"
    codes = list(TOP5_CODES) + list(LOWER_DIVISION_CODES)

    if not args.skip_players:
        print("Player data (ESPN)...", flush=True)
        if subprocess.run([sys.executable, "scripts/download_espn_players.py", *codes, "--season", str(season)]).returncode:
            print("⚠️  ESPN download failed - using the player data already on disk.")

    fx_path = f"{CLUB_DATA_DIR}/fixtures_live.csv"
    odds = {}
    def remember(rows):
        for r in rows:
            if r.get("AvgH"):
                odds[(r["Div"], r["HomeTeam"], r["AwayTeam"])] = r
    if os.path.exists(fx_path):
        remember(read_rows(open(fx_path, encoding="utf-8-sig", newline="").read())[1])
    try:
        text = fetch("fixtures.csv")
        remember(read_rows(text)[1])
        with open(fx_path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    except Exception as e:
        print(f"⚠️  fixture list not refreshed: {e}")

    print("Results...")
    os.makedirs(f"{CLUB_DATA_DIR}/backup", exist_ok=True)
    for code in codes:
        path = f"{CLUB_DATA_DIR}/{'top5' if code in TOP5_CODES else 'lower'}/{code}/{tag}.csv"
        old = read_rows(open(path, encoding="utf-8-sig", newline="").read())[1] if os.path.exists(path) else []
        try:
            header, rows = read_rows(fetch(f"mmz4281/{tag}/{code}.csv"))
        except Exception as e:
            print(f"  {code}: ⚠️  not refreshed ({e})")
            continue
        remember(old)  # odds of games already dropped from the fixture list
        extra = fill_from_espn(code, season, header, rows, {k[1:]: v for k, v in odds.items() if k[0] == code})
        if os.path.exists(path):
            shutil.copy(path, f"{CLUB_DATA_DIR}/backup/{code}_{tag}.csv")
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore", restval="")
            w.writeheader(); w.writerows(rows + extra)
        no_odds = sum(1 for r in extra if not r.get("AvgH"))
        print(f"  {code}: {len(rows)} official + {len(extra)} from ESPN, last game {(rows + extra)[-1]['Date']}"
              + (f"  ({no_odds} without odds)" if no_odds else ""))


if __name__ == "__main__":
    main()
