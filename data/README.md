# Data

Raw data and trained models are not committed: the files are large and come from third-party
sources with their own terms. Rebuild them locally with the scripts in `scripts/`:

| Data | Source | Script |
|---|---|---|
| Match results (top-5 leagues) | football-data.co.uk, FBref | `scrape_fbref_soccerdata.py` |
| Expected goals (xG, PPDA) | Understat | `download_understat_sfc.py`, `generate_historical_xg.py` |
| Club Elo ratings | clubelo.com | `download_clubelo.py`, `scrape_clubelo_historical.py` |
| Player / match ratings | SofaScore | `download_sofascore.py` |
| Squad values and wages | Transfermarkt, Capology | `download_financials.py`, `aggregate_team_values.py` |
| Enrichment merge | — | `enrich_data.py` |

Expected layout after download:

```
data/club/top5/<league>/<season>.csv      # football-data.co.uk mmz4281/<season>/<league>.csv
data/club/lower/<league>/<season>.csv     # optional second divisions (E1, SP2, D2, I2, F2)
data/club/xg/understat/<league>/<season>.csv  # Understat xG 2017/18-2025/26 via xgtables.io (scripts/download_understat_xg.py)
data/club/bet_log.csv                     # written by predict.py, read by scripts/clv_report.py
data/club/players/<league>/<season>.csv   # player-match stats from scripts/download_espn_players.py (ESPN)
data/club/odds_closing.csv                # pre-kick-off odds from scripts/odds_snapshot.py (The Odds API)
data/club/odds_snapshots/*.json           # raw Odds API responses saved by predict.py --odds-api and odds_snapshot.py
data/club/matches.csv
data/club/historical_xg.csv
data/club/elo/*.csv
data/club/injuries.csv
```

`data/club/templates/` shows the column format of the optional enrichment files.
