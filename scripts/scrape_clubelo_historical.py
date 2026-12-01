import requests
import pandas as pd
import glob
import os
import io
import time
from datetime import datetime

# Exact ClubElo URL segments
CLUB_ELO_MAP = {
    "Ath Bilbao": "Bilbao",
    "Ath Madrid": "Atletico",
    "Bayern Munich": "Bayern",
    "Ein Frankfurt": "Frankfurt",
    "Espanol": "Espanyol",
    "FC Koln": "Koeln",
    "Greuther Furth": "Fuerth",
    "M'gladbach": "Gladbach",
    "Man City": "ManCity",
    "Man United": "ManUnited",
    "Nott'm Forest": "Forest",
    "Paris SG": "PSG",
    "RB Leipzig": "RBLeipzig",
    "Real Madrid": "RealMadrid",
    "Sheffield United": "SheffieldUnited",
    "St Etienne": "StEtienne",
    "St Pauli": "StPauli",
    "West Ham": "WestHam",
    "Vallecano": "RayoVallecano",
    "Sociedad": "Sociedad",
    "Betis": "Betis",
    "Gladbach": "Gladbach",
    "Hertha": "Hertha",
    "Wolfsburg": "Wolfsburg",
    "Leverkusen": "Leverkusen",
    "Freiburg": "Freiburg",
    "Augsburg": "Augsburg",
    "Mainz": "Mainz",
    "Hoffenheim": "Hoffenheim",
    "Bielefeld": "Bielefeld",
    "Bochum": "Bochum",
    "Schalke 04": "Schalke",
    "Darmstadt": "Darmstadt",
    "Heidenheim": "Heidenheim",
    "Union Berlin": "UnionBerlin",
    "Holstein Kiel": "HolsteinKiel",
    "Werder Bremen": "Werder",
}

def get_clubelo_name(name):
    if name in CLUB_ELO_MAP:
        return CLUB_ELO_MAP[name]
    return name.replace(" ", "")

def main():
    # 1. Get unique teams from historical data
    teams = set()
    for f in glob.glob('data/club/top5/**/*.csv', recursive=True):
        df = pd.read_csv(f)
        teams.update(df['HomeTeam'].unique())
        teams.update(df['AwayTeam'].unique())
    
    sorted_teams = sorted(list(teams))
    print(f"Found {len(sorted_teams)} unique teams.")

    all_elo_data = []

    # 2. Scrape each team
    for team in sorted_teams:
        ce_name = get_clubelo_name(team)
        url = f"http://api.clubelo.com/{ce_name}"
        print(f"Scraping {team} (ClubElo: {ce_name})...")
        
        try:
            response = requests.get(url, timeout=15)
            if response.status_code == 200:
                df = pd.read_csv(io.StringIO(response.text))
                if df.empty or 'Elo' not in df.columns:
                    print(f"  No data found for {ce_name}")
                    continue
                    
                df['From'] = pd.to_datetime(df['From'])
                df['To'] = pd.to_datetime(df['To'])
                df = df[df['To'] >= '2021-01-01']
                
                df['CanonicalName'] = team
                all_elo_data.append(df[['CanonicalName', 'Elo', 'From', 'To']])
                print(f"  Success: {len(df)} rows.")
            else:
                print(f"  Error: Status code {response.status_code}")
        except Exception as e:
            print(f"  Error scraping {team}: {e}")
        
        time.sleep(0.3)

    # 3. Combine and save
    if all_elo_data:
        master_df = pd.concat(all_elo_data, ignore_index=True)
        master_df.to_csv("data/clubelo_historical.csv", index=False)
        print(f"Saved {len(master_df)} ELO intervals to data/clubelo_historical.csv")
    else:
        print("No data scraped.")

if __name__ == "__main__":
    main()
