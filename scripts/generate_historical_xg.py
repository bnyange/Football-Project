import soccerdata as sd
import pandas as pd
import os
from football_predictor.data import canonical_team_name

def generate():
    print("🚀 Fetching Advanced Understat Metrics for all Top 5 leagues...")
    leagues = ['ENG-Premier League', 'ESP-La Liga', 'GER-Bundesliga', 'ITA-Serie A', 'FRA-Ligue 1']
    seasons = ['2122', '2223', '2324', '2425', '2526']
    
    understat = sd.Understat(leagues=leagues, seasons=seasons)
    df = understat.read_team_match_stats().reset_index()
    
    league_mapping = {
        'ENG-Premier League': 'E0',
        'ESP-La Liga': 'SP1',
        'GER-Bundesliga': 'D1',
        'ITA-Serie A': 'I1',
        'FRA-Ligue 1': 'F1'
    }
    
    records = []
    for _, row in df.iterrows():
        # Normalize Date to YYYY-MM-DD string
        date_str = pd.to_datetime(row['date']).strftime('%Y-%m-%d')
        league = league_mapping.get(row['league'], row['league'])
        
        # Add Home Team record
        records.append({
            'Date': date_str,
            'League': league,
            'Team': canonical_team_name(row['home_team']),
            'xG_For': row['home_xg'],
            'xG_Against': row['away_xg'],
            'Deep_For': row['home_deep_completions'],
            'Deep_Against': row['away_deep_completions'],
            'PPDA': row['home_ppda'],
            'Opp_PPDA': row['away_ppda']
        })
        # Add Away Team record
        records.append({
            'Date': date_str,
            'League': league,
            'Team': canonical_team_name(row['away_team']),
            'xG_For': row['away_xg'],
            'xG_Against': row['home_xg'],
            'Deep_For': row['away_deep_completions'],
            'Deep_Against': row['home_deep_completions'],
            'PPDA': row['away_ppda'],
            'Opp_PPDA': row['home_ppda']
        })
    
    final_df = pd.DataFrame(records)
    # Remove duplicates
    final_df = final_df.drop_duplicates(subset=['Date', 'Team'])
    final_df.to_csv('data/club/historical_xg.csv', index=False)
    print(f"✨ Successfully generated data/club/historical_xg.csv with {len(final_df)} unique records (including Field Tilt metrics).")

if __name__ == "__main__":
    generate()
