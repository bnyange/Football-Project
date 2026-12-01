TOP_FIVE_LEAGUES = {
    "E0": "Premier League",
    "SP1": "La Liga",
    "D1": "Bundesliga",
    "I1": "Serie A",
    "F1": "Ligue 1",
    # --- ADD CUP COMPETITIONS BELOW ---
    "UCL": "UEFA Champions League",
    "FAC": "FA Cup",
    "CDR": "Copa del Rey"
}


def season_code(start_year: int) -> str:
    end_year = (start_year + 1) % 100
    return f"{start_year % 100:02d}{end_year:02d}"
