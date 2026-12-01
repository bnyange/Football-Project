import pandas as pd
import glob
import os
from football_predictor.data import canonical_team_name

def aggregate():
    print("🚀 Aggregating Team Market Values...")
    player_files = glob.glob("data/club/tm_players_*.csv")
    team_values = {}
    
    for f in player_files:
        try:
            df = pd.read_csv(f)
            # Sum market_value_m per team
            squad_values = df.groupby('team')['market_value_m'].sum()
            for team, val in squad_values.items():
                canon = canonical_team_name(team)
                # Store the most recent (last file processed usually latest)
                team_values[canon] = val
        except: continue
        
    if team_values:
        df_out = pd.DataFrame(list(team_values.items()), columns=['Team', 'Market_Value_M'])
        df_out.to_csv("data/club/team_market_values.csv", index=False)
        print(f"✨ Saved {len(team_values)} team values to data/club/team_market_values.csv")
    else:
        print("⚠️ No team values found.")

if __name__ == "__main__":
    aggregate()
