#!/usr/bin/env python3
from __future__ import annotations

import argparse
from io import StringIO
from pathlib import Path

import pandas as pd
import requests


BASE_URL = "https://www.eloratings.net"
WORLD_ELO_DIR = "data/international/world_elo"


def load_team_map() -> dict[str, str]:
    """
    en.teams.tsv maps country codes to readable names.
    The file is not a clean two-column TSV all the way through, so we only use
    the first two fields on each line.
    """
    resp = requests.get(f"{BASE_URL}/en.teams.tsv", headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    resp.raise_for_status()

    mapping: dict[str, str] = {}
    for line in resp.content.decode("utf-8", errors="replace").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            code = parts[0].strip()
            name = parts[1].strip()
            if code and name:
                mapping[code] = name
    return mapping


def fetch_year(year: int, team_map: dict[str, str]) -> pd.DataFrame:
    """
    Year pages expose a TSV endpoint like https://www.eloratings.net/2026.tsv.
    The first useful columns are:
      1 = rank
      2 = team code
      3 = Elo rating
    """
    url = f"{BASE_URL}/{year}.tsv"
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    resp.raise_for_status()

    text = resp.content.decode("utf-8", errors="replace")
    df = pd.read_csv(StringIO(text), sep="\t", header=None, engine="python")
    if df.empty or df.shape[1] < 4:
        raise ValueError(f"unexpected TSV shape for {year}: {df.shape}")

    out = pd.DataFrame(
        {
            "Year": year,
            "Rank": pd.to_numeric(df.iloc[:, 1], errors="coerce"),
            "Code": df.iloc[:, 2].astype(str).str.strip(),
            "Elo": pd.to_numeric(df.iloc[:, 3], errors="coerce"),
        }
    )
    out["Team"] = out["Code"].map(team_map).fillna(out["Code"])
    out = out.dropna(subset=["Team", "Elo"]).drop_duplicates(subset=["Team"])
    return out[["Year", "Rank", "Code", "Team", "Elo"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-year", type=int, default=1901)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--output-dir", default=WORLD_ELO_DIR)
    parser.add_argument("--combined", default=f"{WORLD_ELO_DIR}/world_elo_all_years.csv")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    team_map = load_team_map()
    all_rows = []

    for year in range(args.start_year, args.end_year + 1):
        print(f"Fetching {year} ...")
        try:
            df = fetch_year(year, team_map)
            out_path = Path(args.output_dir) / f"{year}.csv"
            df.to_csv(out_path, index=False)
            all_rows.append(df[["Year", "Team", "Elo"]])
            print(f"  saved {len(df)} rows to {out_path}")
        except Exception as exc:
            print(f"  failed for {year}: {exc}")

    if all_rows:
        combined = pd.concat(all_rows, ignore_index=True).drop_duplicates(subset=["Year", "Team"])
        combined.to_csv(args.combined, index=False)
        print(f"Saved combined file to {args.combined}")


if __name__ == "__main__":
    main()
