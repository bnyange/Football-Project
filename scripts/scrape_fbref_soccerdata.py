import soccerdata as sd
import pandas as pd
import os
import time

def scrape_top_5():
    # Top 5 European Leagues in soccerdata format
    leagues = ["ENG-Premier League", "ESP-La Liga", "GER-Bundesliga", "ITA-Serie A", "FRA-Ligue 1"]
    seasons = ["2021", "2122", "2223", "2324", "2425", "2526"] 
    
    all_leagues_data = []
    
    for league in leagues:
        print(f"🚀 Initializing FBref scraper for {league}...")
        try:
            fbref = sd.FBref(leagues=league, seasons=seasons)
            
            print(f"  Fetching shooting stats for {league}...")
            shooting = fbref.read_team_match_stats(stat_type="shooting")
            
            # Reset index to get team, game_id, etc. as columns
            df_shoot = shooting.reset_index()
            
            # Flatten columns: ('Standard', 'Sh') -> 'sh'
            new_cols = []
            for col in df_shoot.columns:
                if isinstance(col, tuple):
                    group, name = col
                    new_cols.append(name.lower() if name else group.lower())
                else:
                    new_cols.append(col.lower())
            df_shoot.columns = new_cols
            
            # Mapping soccerdata names to project expected names
            rename_map = {
                'gf': 'gf', 'ga': 'ga', 'sh': 'sh', 'sot': 'sot',
                'dist': 'dist', 'fk': 'fk', 'pk': 'pk', 'pkatt': 'pkatt', 'xg': 'xg'
            }
            df_shoot = df_shoot.rename(columns=rename_map)
            
            # Normalize season: '2122' -> 2022
            if 'season' in df_shoot.columns:
                df_shoot['season'] = df_shoot['season'].apply(lambda x: 2000 + int(x[2:]) if isinstance(x, str) and len(x) == 4 else x)
            
            # Reorder/Select columns
            keep_cols = [
                'date', 'time', 'round', 'day', 'venue', 'result', 'gf', 'ga', 'opponent',
                'sh', 'sot', 'dist', 'fk', 'pk', 'pkatt', 'season', 'team', 'league'
            ]
            existing_cols = [c for c in keep_cols if c in df_shoot.columns]
            league_df = df_shoot[existing_cols]
            
            # Map league names to display names
            league_map = {
                "ENG-Premier League": "Premier League",
                "ESP-La Liga": "La Liga",
                "GER-Bundesliga": "Bundesliga",
                "ITA-Serie A": "Serie A",
                "FRA-Ligue 1": "Ligue 1"
            }
            league_df['comp'] = league_map.get(league, league)
            
            all_leagues_data.append(league_df)
            print(f"  ✅ Successfully fetched {len(league_df)} matches for {league}")
            
            # Respectful delay
            time.sleep(10)
            
        except Exception as e:
            print(f"  ❌ Error fetching data for {league}: {e}")

    if all_leagues_data:
        final_df = pd.concat(all_leagues_data)
        final_df.to_csv("data/club/matches.csv", index=False)
        print(f"\n✨ Successfully saved total {len(final_df)} matches to matches_new.csv")
    else:
        print("\n⚠️ No data was fetched.")

if __name__ == "__main__":
    scrape_top_5()
