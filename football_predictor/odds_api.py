"""
The Odds API (https://the-odds-api.com) client: live bookmaker prices for the
leagues this project predicts.

Used for two things only, never as a model feature:
  - best price at bet time across many more bookmakers than the
    football-data.co.uk fixture file carries (predict.py --odds-api), and
  - pre-kick-off snapshots for closing-line value (scripts/odds_snapshot.py),
    so clv_report.py does not have to wait for football-data's closing odds.

The key is read from the ODDS_API_KEY environment variable. Quota: each
/odds request costs (markets x regions) credits, so the default h2h + totals
over uk + eu is 4 credits per league; requests that return no events are free.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher

import requests

API_BASE = "https://api.the-odds-api.com/v4"

# football-data.co.uk division code -> The Odds API sport key. Run
# `python scripts/odds_snapshot.py --check` to confirm them against /sports.
SPORT_KEYS = {
    "E0": "soccer_epl",
    "SP1": "soccer_spain_la_liga",
    "D1": "soccer_germany_bundesliga",
    "I1": "soccer_italy_serie_a",
    "F1": "soccer_france_ligue_one",
    "E1": "soccer_efl_champ",
    "SP2": "soccer_spain_segunda_division",
    "D2": "soccer_germany_bundesliga2",
    "I2": "soccer_italy_serie_b",
    "F2": "soccer_france_ligue_two",
}

# football-data.co.uk short names whose bookmaker spelling is too different
# for fuzzy matching alone.
ALIASES = {
    "man united": "manchester united", "man city": "manchester city",
    "nott'm forest": "nottingham forest", "wolves": "wolverhampton wanderers",
    "sheffield united": "sheffield utd", "qpr": "queens park rangers",
    "ath madrid": "atletico madrid", "ath bilbao": "athletic bilbao",
    "sociedad": "real sociedad", "betis": "real betis", "espanol": "espanyol",
    "vallecano": "rayo vallecano", "celta": "celta vigo", "la coruna": "deportivo la coruna",
    "sp gijon": "sporting gijon", "santander": "racing santander", "celta b": "celta vigo b", "rc celta fortuna": "celta vigo b",
    "sociedad b": "real sociedad b", "real sociedad ii": "real sociedad b", "fc cologne": "koln",
    "internazionale": "inter milan",
    "ein frankfurt": "eintracht frankfurt", "m'gladbach": "borussia monchengladbach",
    "fc koln": "koln", "greuther furth": "furth", "paris sg": "paris saint germain",
    "inter": "inter milan", "milan": "ac milan", "ac milan": "ac milan", "st etienne": "saint etienne",
}

# Club-type prefixes that carry no identity. "fc" and "ac" are kept: they
# separate Paris FC from Paris SG and AC Milan from Inter Milan.
_NOISE = {"afc", "cf", "sc", "cd", "ud", "rc", "sd", "sv", "vfb", "vfl", "tsg",
          "fsv", "ssc", "as", "us", "ss", "calcio", "club", "de", "the", "1", "1899", "04"}


def api_key() -> str | None:
    return os.environ.get("ODDS_API_KEY") or None


def _norm(name: str) -> str:
    n = ALIASES.get((name or "").strip().lower(), (name or "").strip().lower())
    n = unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode()
    n = re.sub(r"[^a-z0-9 ]", " ", n.replace("&", " and "))
    return " ".join(t for t in n.split() if t not in _NOISE)


def name_similarity(a: str, b: str) -> float:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if ("b" in na.split()) != ("b" in nb.split()):
        return 0.0  # a reserve side ("Celta B") is never its senior team
    short, long_ = sorted((na.split(), nb.split()), key=len)
    if set(short) <= set(long_):  # "Hertha" vs "Hertha Berlin"
        return 0.9
    # Token by token, so one shared word ("Manchester") cannot carry a
    # different club ("United" vs "City"): any unmatched word halves the score.
    per = [max(SequenceMatcher(None, t, u).ratio() for u in long_) for t in short]
    score = sum(per) / len(per)
    return score * 0.5 if min(per) < 0.5 else score


class OddsAPIError(RuntimeError):
    pass


def _get(path: str, key: str, **params) -> tuple[object, dict]:
    resp = requests.get(f"{API_BASE}{path}", params={"apiKey": key, **params}, timeout=20)
    if resp.status_code == 401:
        raise OddsAPIError("The Odds API rejected the key (401) - check ODDS_API_KEY.")
    if resp.status_code == 429:
        raise OddsAPIError("The Odds API quota or rate limit was hit (429).")
    if resp.status_code == 422:
        raise OddsAPIError(f"The Odds API refused the request (422): {resp.text[:200]}")
    resp.raise_for_status()
    quota = {k: resp.headers.get(f"x-requests-{k}") for k in ("remaining", "used", "last")}
    return resp.json(), quota


def list_sports(key: str) -> list[dict]:
    """All sports the key can see (free: no quota cost)."""
    data, _ = _get("/sports", key, all="true")
    return data


def fetch_odds(league_codes, key: str, regions: str = "uk,eu", markets: str = "h2h,totals",
               snapshot_dir: str | None = None) -> tuple[dict, dict]:
    """{league_code: [event, ...]} for the given leagues, plus the last quota headers.

    Each raw response is saved under snapshot_dir (if given) so prices can be
    audited or replayed later."""
    out, quota = {}, {}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for code in league_codes:
        sport = SPORT_KEYS.get(code)
        if not sport:
            continue
        events, quota = _get(f"/sports/{sport}/odds", key, regions=regions, markets=markets,
                             oddsFormat="decimal", dateFormat="iso")
        out[code] = events
        if snapshot_dir:
            os.makedirs(snapshot_dir, exist_ok=True)
            with open(os.path.join(snapshot_dir, f"{stamp}_{code}.json"), "w") as f:
                json.dump(events, f)
    return out, quota


def fetch_event_market(league_code: str, event_id: str, market: str, key: str,
                       regions: str = "uk,eu") -> tuple[dict, dict]:
    """One event's odds for an 'additional' market such as btts (per-event endpoint)."""
    return _get(f"/sports/{SPORT_KEYS[league_code]}/events/{event_id}/odds", key,
                regions=regions, markets=market, oddsFormat="decimal", dateFormat="iso")


def parse_time(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def summarise_event(event: dict) -> dict:
    """Best and average decimal price per selection across bookmakers.

    Selections: H/D/A (h2h), O25/U25 (totals at 2.5), BTTS_Y/BTTS_N (btts).
    Returns {selection: {"best": price, "book": title, "avg": mean, "n": books}}."""
    home, away = event.get("home_team"), event.get("away_team")
    prices: dict[str, list[tuple[float, str]]] = {}
    for bk in event.get("bookmakers", []):
        for mk in bk.get("markets", []):
            for oc in mk.get("outcomes", []):
                name, price = oc.get("name"), oc.get("price")
                if not price or price <= 1.0:
                    continue
                sel = None
                if mk.get("key") == "h2h":
                    sel = "H" if name == home else "A" if name == away else "D" if name == "Draw" else None
                elif mk.get("key") == "totals" and oc.get("point") == 2.5:
                    sel = {"Over": "O25", "Under": "U25"}.get(name)
                elif mk.get("key") == "btts":
                    sel = {"Yes": "BTTS_Y", "No": "BTTS_N"}.get(name)
                if sel:
                    prices.setdefault(sel, []).append((float(price), bk.get("title") or bk.get("key")))
    summary = {}
    for sel, lst in prices.items():
        best, book = max(lst)
        summary[sel] = {"best": best, "book": book, "avg": sum(p for p, _ in lst) / len(lst), "n": len(lst)}
    return summary


def match_events(fixtures, events_by_league: dict, max_days: float = 1.0, min_score: float = 0.6) -> dict:
    """Pair our fixtures with Odds API events.

    fixtures: iterable of objects with league_code, date, home_team, away_team.
    Only events of the same league whose kick-off is within max_days of the
    fixture date are considered; both team names must be similar (>= min_score)
    and each event is used at most once. Returns {(home, away): event}."""
    matched, used = {}, set()
    for f in fixtures:
        best, best_score = None, 0.0
        for ev in events_by_league.get(f.league_code, []):
            if ev["id"] in used:
                continue
            kick = parse_time(ev["commence_time"]).replace(tzinfo=None)
            if abs((kick.date() - f.date.date()).days) > max_days:
                continue
            sh, sa = name_similarity(f.home_team, ev["home_team"]), name_similarity(f.away_team, ev["away_team"])
            if min(sh, sa) < min_score:
                continue
            if sh + sa > best_score:
                best, best_score = ev, sh + sa
        if best is not None:
            used.add(best["id"])
            matched[(f.home_team, f.away_team)] = best
    return matched


def is_pre_kickoff(event: dict, now: datetime | None = None) -> bool:
    now = now or datetime.now(timezone.utc)
    return parse_time(event["commence_time"]) > now + timedelta(seconds=0)
