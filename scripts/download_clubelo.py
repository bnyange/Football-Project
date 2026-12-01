import ScraperFC
import pandas as pd
import os
import time
import glob
from datetime import datetime

# Mapping from our names to ClubElo names (before removing spaces)
CLUBELO_MAPPING = {
    "Man City": "ManCity",
    "Man United": "ManUnited",
    "West Ham": "WestHam",
    "Aston Villa": "AstonVilla",
    "Tottenham": "Tottenham",
    "Newcastle": "Newcastle",
    "Chelsea": "Chelsea",
    "Brighton": "Brighton",
    "Liverpool": "Liverpool",
    "Arsenal": "Arsenal",
    "Bayern Munich": "Bayern",
    "Leverkusen": "Leverkusen",
    "Dortmund": "Dortmund",
    "RB Leipzig": "RBLeipzig",
    "Stuttgart": "Stuttgart",
    "Ein Frankfurt": "Frankfurt",
    "Freiburg": "Freiburg",
    "Wolfsburg": "Wolfsburg",
    "M'gladbach": "Gladbach",
    "Gladbach": "Gladbach",
    "Mainz": "Mainz",
    "Ath Madrid": "Atletico",
    "Ath Bilbao": "Bilbao",
    "Sociedad": "Sociedad",
    "Betis": "Betis",
    "Barcelona": "Barcelona",
    "Real Madrid": "RealMadrid",
    "Girona": "Girona",
    "Sevilla": "Sevilla",
    "Valencia": "Valencia",
    "Villarreal": "Villarreal",
    "Inter": "Inter",
    "Milan": "Milan",
    "Atalanta": "Atalanta",
    "Roma": "Roma",
    "Juventus": "Juventus",
    "Napoli": "Napoli",
    "Bologna": "Bologna",
    "Lazio": "Lazio",
    "Fiorentina": "Fiorentina",
    "Torino": "Torino",
    "Paris SG": "ParisSG",
    "Lille": "Lille",
    "Monaco": "Monaco",
    "Marseille": "Marseille",
    "Lens": "Lens",
    "Nice": "Nice",
    "Brest": "Brest",
    "Rennes": "Rennes",
    "Lyon": "Lyon",
    "Toulouse": "Toulouse",
    "Paris Saint Germain": "ParisSG",
    "FC Bayern Munchen": "Bayern",
    "AC Milan": "Milan",
    "Real Valladolid": "Valladolid",
    "Real Sociedad": "Sociedad",
    "Atletico Madrid": "Atletico",
    "Atletico de Madrid": "Atletico",
    "Sevilla FC": "Sevilla",
    "Valencia CF": "Valencia",
    "Inter Milan": "Inter",
    "Internazionale": "Inter",
    "AS Roma": "Roma",
    "SS Lazio": "Lazio",
    "Hellas Verona": "Verona",
    "Stade Rennes": "Rennes",
    "Verona": "Verona",
    "Nott'm Forest": "Forest",
    "Leicester City": "Leicester",
    "Wolverhampton Wanderers": "Wolves",
    "Brighton & Hove Albion": "Brighton",
    "West Ham United": "WestHam",
    "Newcastle United": "Newcastle",
    "Sheffield United": "SheffieldUnited",
    "Norwich City": "Norwich",
    "Bayer Leverkusen": "Leverkusen",
    "Borussia Dortmund": "Dortmund",
    "Eintracht Frankfurt": "Frankfurt",
    "Werder Bremen": "Werder",
    "VfB Stuttgart": "Stuttgart",
    "FSV Mainz 05": "Mainz",
    "Athletic Club": "Bilbao",
    "Real Betis": "Betis",
    "Bayern Munich": "Bayern",
    "Crystal Palace": "CrystalPalace",
    "Espanol": "Espanyol",
    "Greuther Furth": "Fuerth",
    "Holstein Kiel": "Holstein",
    "Las Palmas": "LasPalmas",
    "Le Havre": "LeHavre",
    "Paris FC": "ParisFC",
    "Schalke 04": "Schalke",
    "St Etienne": "Saint-Etienne",
    "St Pauli": "StPauli",
    "Union Berlin": "UnionBerlin",
    "Vallecano": "RayoVallecano",
    "West Ham": "WestHam",
}

# Targeted range based on dataset check
MIN_DATE = datetime(2026, 1, 1)
MAX_DATE = datetime(2026, 6, 1)

def download():
    print(f"🚀 Downloading ClubElo data (Range: {MIN_DATE.date()} to {MAX_DATE.date()})...")
    scraper = ScraperFC.ClubElo()
    
    teams = set()
    for f in glob.glob('data/club/top5/**/*.csv', recursive=True):
        df = pd.read_csv(f)
        teams.update(df['HomeTeam'].unique())
        teams.update(df['AwayTeam'].unique())
    
    output_dir = "data/club/elo"
    os.makedirs(output_dir, exist_ok=True)
    
    for team in sorted(list(teams)):
        output_path = os.path.join(output_dir, f"{team.replace(' ', '_')}.csv")
        if os.path.exists(output_path): continue
            
        ce_name = CLUBELO_MAPPING.get(team, team).replace(" ", "")
        print(f"  Fetching Elo for {team}...")
        try:
            df = scraper.scrape_team(ce_name)
            if df is not None and not df.empty:
                # Filter by date
                df['From'] = pd.to_datetime(df['From'])
                df['To'] = pd.to_datetime(df['To'])
                
                # Keep records where the interval overlaps with our dataset range
                mask = (df['To'] >= MIN_DATE) & (df['From'] <= MAX_DATE)
                filtered_df = df[mask]
                
                if not filtered_df.empty:
                    filtered_df.to_csv(output_path, index=False)
                    print(f"    ✅ Filtered & Saved ({len(filtered_df)} records).")
                else:
                    print(f"    ⚠️ No records in date range.")
            else:
                print(f"    ⚠️ Empty response.")
            time.sleep(1.0) # More delay for reliability
        except Exception as e:
            print(f"    ❌ Error: {e}")

if __name__ == "__main__":
    download()
