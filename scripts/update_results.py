"""Download the current season's top-5 league results from football-data.co.uk.

Writes data/club/top5/<season>/<LEAGUE>.csv (e.g. top5/2627/E0.csv), the files
train.py and predict.py build team history from. Without this, form, Elo-style
ratings and league tables freeze at whenever these files were last refreshed.

Safety: a download only replaces the existing file if it parses as a
football-data results CSV and has at least as many rows as the current file
(the season file only ever grows), and it is written via a temp file + atomic
rename so a failed download can never leave a truncated CSV behind.

Usage (from the repo root):
    python scripts/update_results.py              # current season
    python scripts/update_results.py --season 2526
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import urllib.request
from datetime import date

LEAGUES = ["E0", "SP1", "D1", "I1", "F1"]
BASE_URL = "https://football-data.co.uk/mmz4281/{season}/{league}.csv"
DEST_DIR = "data/club/top5"
REQUIRED_COLUMNS = {"Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}


def current_season_code(today: date | None = None) -> str:
    """'2627' for the 2026-27 season. Seasons are treated as starting in July."""
    today = today or date.today()
    start = today.year if today.month >= 7 else today.year - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def _count_rows(text: str) -> tuple[int, set[str]]:
    reader = csv.DictReader(io.StringIO(text))
    rows = [r for r in reader if (r.get("HomeTeam") or "").strip()]
    return len(rows), set(reader.fieldnames or [])


def update_results(season: str | None = None, leagues: list[str] | None = None,
                   dest_dir: str = DEST_DIR, timeout: float = 30.0) -> dict[str, int]:
    """Refresh each league's season CSV. Returns {league: new_rows_added}.

    Never raises for a single league's failure - it reports and keeps the
    existing file, so a flaky download can't block predictions.
    """
    season = season or current_season_code()
    leagues = leagues or LEAGUES
    out_dir = os.path.join(dest_dir, season)
    os.makedirs(out_dir, exist_ok=True)
    added: dict[str, int] = {}

    print(f"📥 Updating {season} results from football-data.co.uk...")
    for league in leagues:
        url = BASE_URL.format(season=season, league=league)
        path = os.path.join(out_dir, f"{league}.csv")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            text = raw.decode("utf-8-sig", errors="replace")
            new_rows, columns = _count_rows(text)
            missing = REQUIRED_COLUMNS - columns
            if missing:
                print(f"  ⚠️  {league}: response is not a results CSV (missing {sorted(missing)}) - kept existing file")
                continue

            old_rows = 0
            if os.path.exists(path):
                with open(path, encoding="utf-8-sig", errors="replace") as f:
                    old_rows, _ = _count_rows(f.read())
            if new_rows < old_rows:
                print(f"  ⚠️  {league}: download has {new_rows} rows but existing file has {old_rows} - kept existing file")
                continue

            tmp = path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(raw)
            os.replace(tmp, path)
            added[league] = new_rows - old_rows
            print(f"  ✅ {league}: {new_rows} matches (+{new_rows - old_rows} new)")
        except Exception as exc:  # network errors, timeouts, HTTP errors
            print(f"  ⚠️  {league}: download failed ({exc}) - kept existing file")
    return added


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--season", default=None, help="Season code, e.g. 2627 (default: current season)")
    parser.add_argument("--leagues", nargs="+", default=None, help=f"Subset of {LEAGUES}")
    args = parser.parse_args()
    update_results(args.season, args.leagues)


if __name__ == "__main__":
    main()
