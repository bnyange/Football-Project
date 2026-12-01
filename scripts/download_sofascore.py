import requests
import pandas as pd
import os
import time
from datetime import datetime
from football_predictor.data import canonical_team_name

# SofaScore league IDs (from comps.yaml)
LEAGUES = {
    "England Premier League": {"code": "E0", "id": 17},
    "Spain La Liga":          {"code": "SP1", "id": 8},
    "Germany Bundesliga":     {"code": "D1", "id": 35},
    "Italy Serie A":          {"code": "I1", "id": 23},
    "France Ligue 1":         {"code": "F1", "id": 34},
}

SEASONS_LIMIT = 5  # Last 5 seasons

HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
}

def get_seasons(league_id):
    url = f"https://api.sofascore.com/api/v1/unique-tournament/{league_id}/seasons"
    r = requests.get(url, headers=HEADERS, timeout=10)
    return r.json().get("seasons", [])[:SEASONS_LIMIT]

def get_matches(league_id, season_id):
    matches = []
    page = 0
    while True:
        url = f"https://api.sofascore.com/api/v1/unique-tournament/{league_id}/season/{season_id}/events/last/{page}"
        r = requests.get(url, headers=HEADERS, timeout=10)
        data = r.json()
        events = data.get("events", [])
        if not events:
            break
        matches.extend(events)
        if not data.get("hasNextPage", False):
            break
        page += 1
        time.sleep(1)
    return matches

def get_player_ratings(match_id):
    url = f"https://api.sofascore.com/api/v1/event/{match_id}/lineups"
    r = requests.get(url, headers=HEADERS, timeout=10)
    data = r.json()
    ratings = {"home": [], "away": []}
    for side in ["home", "away"]:
        for p in data.get(side, {}).get("players", []):
            rating = p.get("statistics", {}).get("rating")
            if rating:
                ratings[side].append(float(rating))
    home_avg = sum(ratings["home"]) / len(ratings["home"]) if ratings["home"] else None
    away_avg = sum(ratings["away"]) / len(ratings["away"]) if ratings["away"] else None
    return home_avg, away_avg

def download():
    print("🚀 Starting SofaScore Performance Quality download...")
    output_file = "data/club/sofascore_ratings.csv"

    if os.path.exists(output_file):
        existing_df = pd.read_csv(output_file)
        processed_ids = set(existing_df['match_id'].unique())
    else:
        existing_df = pd.DataFrame()
        processed_ids = set()

    all_data = []

    for league_name, info in LEAGUES.items():
        league_code = info["code"]
        league_id = info["id"]
        print(f"\n📋 {league_name}")

        seasons = get_seasons(league_id)
        for season in seasons:
            season_id = season["id"]
            season_name = season.get("year", season_id)
            print(f"  Fetching matches for {league_name} {season_name}...")
            try:
                matches = get_matches(league_id, season_id)
                finished = [m for m in matches if m.get("status", {}).get("type") == "finished"]
                print(f"    Found {len(finished)} finished matches.")

                for m in finished:
                    m_id = m["id"]
                    if m_id in processed_ids:
                        continue

                    try:
                        home_rating, away_rating = get_player_ratings(m_id)
                        if home_rating and away_rating:
                            date_str = datetime.fromtimestamp(m["startTimestamp"]).strftime('%Y-%m-%d')
                            home_name = m["homeTeam"]["name"]
                            away_name = m["awayTeam"]["name"]
                            all_data.append({
                                'match_id': m_id,
                                'date': date_str,
                                'league': league_code,
                                'home_team': canonical_team_name(home_name),
                                'away_team': canonical_team_name(away_name),
                                'home_rating': round(home_rating, 2),
                                'away_rating': round(away_rating, 2),
                            })
                            print(f"      ✅ Match {m_id}: {home_name} ({home_rating:.2f}) vs {away_name} ({away_rating:.2f})")

                        time.sleep(1.0)

                        if len(all_data) >= 10:
                            new_df = pd.DataFrame(all_data)
                            combined = pd.concat([existing_df, new_df]).drop_duplicates(subset=['match_id'])
                            combined.to_csv(output_file, index=False)
                            existing_df = combined
                            processed_ids.update(new_df['match_id'].unique())
                            all_data = []

                    except Exception as e:
                        print(f"      ❌ Error on match {m_id}: {e}")
                        time.sleep(1)

            except Exception as e:
                print(f"    ❌ Error fetching {league_name} {season_name}: {e}")
                time.sleep(5)

    if all_data:
        new_df = pd.DataFrame(all_data)
        combined = pd.concat([existing_df, new_df]).drop_duplicates(subset=['match_id'])
        combined.to_csv(output_file, index=False)

    print(f"✨ Finished! Data saved to {output_file}")

if __name__ == "__main__":
    os.makedirs("data/club", exist_ok=True)
    download()
