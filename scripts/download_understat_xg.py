#!/usr/bin/env python3
"""
Download Understat's per-match xG (top five leagues, 2017/18-2025/26) from the
free archive at xgtables.io into data/club/xg/understat/<league>/<season>.csv.
The figures are Understat's (understat.com); credit them if you publish anything.

Usage:  python scripts/download_understat_xg.py
"""
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from football_predictor.data import UNDERSTAT_XG_DIR

LEAGUES = ["epl", "la-liga", "bundesliga", "serie-a", "ligue-1"]
SEASONS = range(2017, 2026)  # start year; the archive ends with 2025/26
URL = "https://www.xgtables.io/history/{league}/{season}/fixtures.csv"


def main():
    for league in LEAGUES:
        os.makedirs(f"{UNDERSTAT_XG_DIR}/{league}", exist_ok=True)
        for season in SEASONS:
            dest = f"{UNDERSTAT_XG_DIR}/{league}/{season}.csv"
            for attempt in range(3):
                try:
                    req = urllib.request.Request(URL.format(league=league, season=season),
                                                 headers={"User-Agent": "Mozilla/5.0"})
                    data = urllib.request.urlopen(req, timeout=60).read()
                    if b"home_xg" not in data.split(b"\n", 1)[0]:
                        raise ValueError("unexpected file format")
                    open(dest, "wb").write(data)
                    print(f"{league} {season}: {data.count(b'\n') - 1} matches")
                    break
                except Exception as e:
                    print(f"{league} {season}: attempt {attempt + 1} failed ({e})")
                    time.sleep(2)


if __name__ == "__main__":
    main()
