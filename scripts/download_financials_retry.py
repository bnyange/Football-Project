"""
Retry the wage scrape for whatever's still missing from data/club/team_wages.csv.

The original scripts/download_financials.py cascades: once ChromeDriver
crashes once (confirmed this session - happened mid-run on Spain La Liga
2024-25), every subsequent league/season in the same browser session fails
too ("NoneType has no attribute find_all"), and it only saves once at the
very end, so a late crash loses everything already scraped in that run.

This version: re-initializes the scraper per league (crash in one league
shouldn't take down the others), scrapes only what's actually missing,
appends to the existing CSV rather than overwriting, and prioritizes the
current season first (most predictively valuable, and gets *something*
useful saved even if it crashes partway through the older seasons).
"""
import ScraperFC
import pandas as pd
import os
import time
from football_predictor.data import canonical_team_name

LEAGUES = [
    "Spain La Liga",
    "Germany Bundesliga",
    "Italy Serie A",
    "France Ligue 1",
    "England Premier League",
]
SEASONS = ["2025-26", "2024-25", "2023-24", "2022-23", "2021-22"]
OUT_PATH = "data/club/team_wages.csv"

def load_existing():
    if os.path.exists(OUT_PATH):
        df = pd.read_csv(OUT_PATH)
        have = set(zip(df["League"], df["Season"]))
        return df, have
    return pd.DataFrame(columns=["Season", "League", "Team", "Weekly_Wage_EUR"]), set()

def scrape_one(league, season):
    scraper = ScraperFC.Capology()  # fresh instance per call, deliberately
    df = scraper.scrape_salaries(season, league, "eur")
    if df is None or df.empty:
        return []
    if isinstance(df.columns, pd.MultiIndex):
        club_col = [c for c in df.columns if 'CLUB' in str(c[1]).upper()][0]
        wage_col = [c for c in df.columns if 'GROSS FIXED P/W' in str(c[1]).upper()][0]
        df_agg = df.copy()
        def clean_wage(w):
            if pd.isna(w): return 0.0
            s = str(w).replace('€', '').replace(',', '').replace(' ', '').strip()
            try: return float(s)
            except: return 0.0
        df_agg['wage_numeric'] = df_agg[wage_col].apply(clean_wage)
        df_agg['club_name'] = df_agg[club_col].apply(canonical_team_name)
        agg = df_agg.groupby('club_name')['wage_numeric'].sum().reset_index()
        return [
            {"Season": season, "League": league, "Team": row["club_name"], "Weekly_Wage_EUR": row["wage_numeric"]}
            for _, row in agg.iterrows()
        ]
    return []

def main():
    existing_df, have = load_existing()
    print(f"Already have {len(have)} league-season combos: {sorted(have)}")

    new_rows = []
    for season in SEASONS:
        for league in LEAGUES:
            if (league, season) in have:
                continue
            print(f"  Fetching {league} {season}...")
            try:
                rows = scrape_one(league, season)
                if rows:
                    new_rows.extend(rows)
                    print(f"    OK: {len(rows)} teams")
                else:
                    print("    empty result")
            except Exception as e:
                print(f"    FAILED: {e}")
            time.sleep(2)
            # Save incrementally after every league-season so a later crash
            # doesn't lose what's already been scraped this run.
            if new_rows:
                combined = pd.concat([existing_df, pd.DataFrame(new_rows)], ignore_index=True)
                combined = combined.drop_duplicates(subset=["Season", "League", "Team"], keep="last")
                combined.to_csv(OUT_PATH, index=False)

    print(f"Done. {len(new_rows)} new rows added this run.")

if __name__ == "__main__":
    main()
