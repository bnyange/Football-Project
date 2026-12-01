#!/usr/bin/env python3
import pandas as pd
import os
import glob
from football_predictor.data import canonical_team_name

def enrich_with_fbref_penalties():
    print("🚀 Enriching historical data with FBref penalty stats...")
    
    if not os.path.exists('data/club/matches.csv'):
        print("❌ Error: data/club/matches.csv not found.")
        return
        
    # 1. Load FBref data for penalties
    fbref_df = pd.read_csv('data/club/matches.csv')
    fbref_df['Parsed_Date'] = pd.to_datetime(fbref_df['date']).dt.strftime('%Y-%m-%d')
    fbref_df['Team_Canon'] = fbref_df['team'].apply(canonical_team_name)
    
    # Keep only necessary columns for the merge
    penalty_lookup = fbref_df[['Parsed_Date', 'Team_Canon', 'pk', 'pkatt']].copy()
    penalty_lookup = penalty_lookup.rename(columns={'pk': 'Pen_Goals', 'pkatt': 'Pen_Att'})
    
    # 2. Iterate through data/club/top5 and inject
    target_dir = 'data/club/top5'
    search_pattern = os.path.join(target_dir, "**", "*.csv")
    csv_files = glob.glob(search_pattern, recursive=True)

    total_matches_enriched = 0

    for file_path in csv_files:
        try:
            df = pd.read_csv(file_path)
            if df.empty: continue
            
            # Defragment and remove existing pen columns if they exist
            df = df.loc[:, ~df.columns.duplicated()].copy()
            for col in ['Home_Pen_Goals', 'Home_Pen_Att', 'Away_Pen_Goals', 'Away_Pen_Att']:
                if col in df.columns: df = df.drop(columns=[col])

            # Normalize Local Date
            df['Match_Date_Str'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce').dt.strftime('%Y-%m-%d')
            df['H_Canon'] = df['HomeTeam'].apply(canonical_team_name)
            df['A_Canon'] = df['AwayTeam'].apply(canonical_team_name)
            
            # Merge Home Penalties
            df = pd.merge(
                df, penalty_lookup, 
                left_on=['Match_Date_Str', 'H_Canon'], right_on=['Parsed_Date', 'Team_Canon'], how='left'
            ).drop(columns=['Parsed_Date', 'Team_Canon']).rename(columns={'Pen_Goals': 'Home_Pen_Goals', 'Pen_Att': 'Home_Pen_Att'})

            # Merge Away Penalties
            df = pd.merge(
                df, penalty_lookup, 
                left_on=['Match_Date_Str', 'A_Canon'], right_on=['Parsed_Date', 'Team_Canon'], how='left'
            ).drop(columns=['Parsed_Date', 'Team_Canon']).rename(columns={'Pen_Goals': 'Away_Pen_Goals', 'Away_Pen_Att': 'Away_Pen_Att'})
            
            # Clean up
            df = df.drop(columns=['Match_Date_Str', 'H_Canon', 'A_Canon'])
            df['Home_Pen_Goals'] = df['Home_Pen_Goals'].fillna(0)
            df['Away_Pen_Goals'] = df['Away_Pen_Goals'].fillna(0)
            
            # Save updated file
            df.to_csv(file_path, index=False)
            
            enriched_count = len(df[df['Home_Pen_Goals'] > 0]) + len(df[df['Away_Pen_Goals'] > 0])
            total_matches_enriched += enriched_count
            print(f"✅ Enriched {os.path.basename(file_path)} with FBref penalty data.")
            
        except Exception as e:
            print(f"⚠️ Error processing {file_path}: {e}")

    print(f"\n🎉 Successfully enriched data with {total_matches_enriched} penalty records!")

if __name__ == "__main__":
    enrich_with_fbref_penalties()
