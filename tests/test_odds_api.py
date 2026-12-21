"""Offline checks for football_predictor/odds_api.py (no network, no API key)."""
from datetime import datetime
from types import SimpleNamespace

from football_predictor import odds_api


def _event(eid, home, away, when, books):
    return {"id": eid, "home_team": home, "away_team": away, "commence_time": when,
            "bookmakers": [{"key": k, "title": k.title(), "markets": mk} for k, mk in books]}


def _h2h(h, d, a, home, away):
    return {"key": "h2h", "outcomes": [{"name": home, "price": h}, {"name": away, "price": a},
                                       {"name": "Draw", "price": d}]}


def test_summarise_best_and_average():
    home, away = "Arsenal", "Manchester United"
    ev = _event("e1", home, away, "2026-12-20T16:30:00Z", [
        ("bet365", [_h2h(1.50, 4.5, 6.0, home, away),
                    {"key": "totals", "outcomes": [{"name": "Over", "price": 1.6, "point": 2.5},
                                                   {"name": "Under", "price": 2.3, "point": 2.5},
                                                   {"name": "Over", "price": 1.2, "point": 1.5}]}]),
        ("pinnacle", [_h2h(1.55, 4.4, 6.4, home, away)]),
    ])
    s = odds_api.summarise_event(ev)
    assert s["H"]["best"] == 1.55 and s["H"]["book"] == "Pinnacle"
    assert abs(s["H"]["avg"] - 1.525) < 1e-9 and s["H"]["n"] == 2
    assert s["D"]["best"] == 4.5 and s["A"]["best"] == 6.4
    assert s["O25"]["best"] == 1.6 and s["U25"]["n"] == 1  # the 1.5 line is ignored


def test_match_events_by_name_and_date():
    fx = [SimpleNamespace(league_code="E0", date=datetime(2026, 12, 20), home_team="Man United", away_team="Nott'm Forest"),
          SimpleNamespace(league_code="SP1", date=datetime(2026, 12, 20), home_team="Ath Madrid", away_team="Sociedad"),
          SimpleNamespace(league_code="D1", date=datetime(2026, 12, 20), home_team="M'gladbach", away_team="Ein Frankfurt"),
          SimpleNamespace(league_code="E0", date=datetime(2026, 12, 27), home_team="Man City", away_team="Wolves")]
    events = {
        "E0": [_event("a", "Manchester City", "Wolverhampton Wanderers", "2026-12-20T15:00:00Z", []),
               _event("b", "Manchester United", "Nottingham Forest", "2026-12-20T15:00:00Z", [])],
        "SP1": [_event("c", "Atlético Madrid", "Real Sociedad", "2026-12-20T20:00:00Z", [])],
        "D1": [_event("d", "Borussia Monchengladbach", "Eintracht Frankfurt", "2026-12-20T14:30:00Z", [])],
    }
    m = odds_api.match_events(fx, events)
    assert m[("Man United", "Nott'm Forest")]["id"] == "b"
    assert m[("Ath Madrid", "Sociedad")]["id"] == "c"
    assert m[("M'gladbach", "Ein Frankfurt")]["id"] == "d"
    # a week away from the only Man City event: not matched to the wrong date
    assert ("Man City", "Wolves") not in m


def test_similar_names_do_not_cross_match():
    assert odds_api.name_similarity("Man United", "Manchester City") < 0.6
    assert odds_api.name_similarity("Milan", "Inter Milan") < 0.6
    assert odds_api.name_similarity("Inter", "Inter Milan") == 1.0


def test_common_spellings_still_match():
    for ours, theirs in [("Sheffield Weds", "Sheffield Wednesday"), ("Hamburg", "Hamburger SV"),
                         ("West Brom", "West Bromwich Albion"), ("FC Koln", "1. FC Köln"),
                         ("Union Berlin", "1. FC Union Berlin"), ("Paris SG", "Paris Saint-Germain")]:
        assert odds_api.name_similarity(ours, theirs) >= 0.6, (ours, theirs)
    assert odds_api.name_similarity("Paris FC", "Paris Saint-Germain") < 0.6
