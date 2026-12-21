#!/usr/bin/env python3
"""Per-player per-match rows from ESPN's public (keyless) soccer JSON API, for
the anytime-goalscorer model (football_predictor/scorers.py).

Usage:
    python scripts/download_espn_players.py E0 --season 2026      # 2026/27 so far
    python scripts/download_espn_players.py E0 SP2 --season 2025  # several leagues
    python scripts/download_espn_players.py eng.1 2026-12-13 2026-12-20 --out x.csv

League codes are football-data.co.uk's (E0, E1, SP1, SP2, D1, D2, I1, I2, F1, F2)
or ESPN's (eng.1 ...). Season output goes to data/club/players/<CODE>/<season>.csv.
The ESPN API is unofficial and undocumented: it can change without notice, and
it has no player xG, so the model works from shots and shots on target.

Endpoints used (one scoreboard call per date, one summary call per match):
    https://site.api.espn.com/apis/site/v2/sports/soccer/{league}/scoreboard?dates=YYYYMMDD
    https://site.api.espn.com/apis/site/v2/sports/soccer/{league}/summary?event={id}
Date ranges (dates=A-B) return HTTP 400 for soccer, so we loop per day.

Raw responses are cached under --raw (default ./raw/<league>/); a cached file is reused,
so re-runs cost no requests. Completed matches only are written with minutes; scheduled
matches whose lineups are already published are written with status=pre and blank stats.
"""
import argparse
import csv
import datetime as dt
import gzip
import json
import os
import re
import sys
import time
import urllib.request

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
UA = "Mozilla/5.0"
MIN_INTERVAL = 1.1  # seconds between network requests (politeness)
MAX_TRIES = 10
_last = [0.0]

FIELDS = ["date", "kickoff_utc", "league", "event_id", "status", "team", "opponent",
          "home_away", "team_score", "opp_score", "player_id", "player", "position",
          "started", "sub_on_min", "sub_off_min", "minutes", "goals", "penalty_goals",
          "penalty_attempts", "own_goals", "assists", "shots", "shots_on_target"]

ESPN_CODES = {"E0": "eng.1", "E1": "eng.2", "SP1": "esp.1", "SP2": "esp.2", "D1": "ger.1",
              "D2": "ger.2", "I1": "ita.1", "I2": "ita.2", "F1": "fra.1", "F2": "fra.2"}
FD_CODES = {v: k for k, v in ESPN_CODES.items()}
PLAYERS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "club", "players")


def fetch(url, path, refresh=False):
    if not refresh and os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            return json.loads(f.read().decode("utf-8"))
    wait = MIN_INTERVAL - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json",
                                               "Accept-Encoding": "gzip"})
    for attempt in range(MAX_TRIES):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read()
                if r.headers.get("Content-Encoding") == "gzip" or body[:2] == b"\x1f\x8b":
                    body = gzip.decompress(body)
            break
        except Exception as e:  # noqa: BLE001
            if attempt == MAX_TRIES - 1:
                raise
            print(f"retry {url}: {e}", file=sys.stderr)
            time.sleep(min(120, 3 * 2 ** attempt))  # rides out a dropped connection (~10 min)
    _last[0] = time.time()
    data = json.loads(body.decode("utf-8"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(body)
    return data


def stat(p, name):
    for s in p.get("stats") or []:
        if s.get("name") == name:
            v = s.get("value")
            return None if v is None else int(round(float(v)))
    return None


def parse_minute(display):
    """"75'" -> 75, "45'+2'" -> 45 (stoppage folded into the nominal minute), "" -> None."""
    m = re.match(r"\s*(\d+)", display or "")
    return int(m.group(1)) if m else None


def event_minute(e):
    """Nominal minute of a keyEvent. clock.value is seconds but is capped at period end
    (45'+4' -> 2700), so use it and fall back to the display string."""
    v = (e.get("clock") or {}).get("value")
    if v is not None:
        return int(float(v) // 60) + (0 if float(v) % 60 == 0 else 1) if float(v) > 0 else 0
    return parse_minute((e.get("clock") or {}).get("displayValue"))


def match_length(summary):
    periods = [((e.get("period") or {}).get("number") or 0) for e in summary.get("keyEvents") or []]
    return 120 if periods and max(periods) >= 3 else 90


def parse_summary(league, ev, summary, include_bench=False):
    comp = ev["competitions"][0]
    status = comp["status"]["type"]
    completed = bool(status.get("completed"))
    state = "post" if completed else status.get("state", "")
    teams = {c["team"]["id"]: c for c in comp["competitors"]}
    full = match_length(summary)

    # substitutions / red cards from keyEvents (participants[0] = on, [1] = off)
    sub_on, sub_off, sent_off, pen_taken = {}, {}, {}, {}
    for e in summary.get("keyEvents") or []:
        t = ((e.get("type") or {}).get("type") or "").lower()
        parts = [((p.get("athlete") or {}).get("id")) for p in e.get("participants") or []]
        minute = event_minute(e)
        if t == "substitution" and parts:
            sub_on[parts[0]] = minute
            if len(parts) > 1:
                sub_off[parts[1]] = minute
        elif t.startswith("penalty---") and parts:  # scored / missed / saved: participant is the taker
            pen_taken[parts[0]] = pen_taken.get(parts[0], 0) + 1
        elif "card" in t and "red" in t and parts:  # 'red-card' (beware: 'penalty---scored' contains 'red')
            sent_off[parts[0]] = minute

    rows = []
    for r in summary.get("rosters") or []:
        tid = r["team"]["id"]
        team = r["team"].get("displayName")
        opp_c = next((c for k, c in teams.items() if k != tid), None)
        me_c = teams.get(tid, {})
        for p in r.get("roster") or []:
            a = p.get("athlete") or {}
            pid = a.get("id")
            starter = bool(p.get("starter"))
            subbed_in = bool(p.get("subbedIn"))
            if not include_bench and not starter and not subbed_in and completed:
                continue
            plays = p.get("plays") or []
            # fallbacks from roster plays if keyEvents missed the sub
            on = 0 if starter else sub_on.get(pid)
            off = sub_off.get(pid) or sent_off.get(pid)
            if not starter and subbed_in and on is None:
                subs = [parse_minute(x["clock"]["displayValue"]) for x in plays if x.get("substitution")]
                on = subs[0] if subs else None
            if p.get("subbedOut") and off is None:
                subs = [parse_minute(x["clock"]["displayValue"]) for x in plays if x.get("substitution")]
                off = subs[-1] if subs else None
            if off is None:
                reds = [parse_minute(x["clock"]["displayValue"]) for x in plays if x.get("redCard")]
                off = reds[0] if reds else None
            minutes = ""
            if completed:
                if starter or subbed_in:
                    start = on if on is not None else (0 if starter else None)
                    end = off if off is not None else full
                    minutes = max(0, min(end, full) - start) if start is not None else ""
                else:
                    minutes = 0
            pens = sum(1 for x in plays if x.get("didScore") and x.get("penaltyKick") and not x.get("ownGoal"))
            g = stat(p, "totalGoals")
            rows.append({
                "date": ev["date"][:10], "kickoff_utc": ev["date"], "league": league,
                "event_id": ev["id"], "status": state, "team": team,
                "opponent": (opp_c or {}).get("team", {}).get("displayName"),
                "home_away": r.get("homeAway"),
                "team_score": me_c.get("score") if completed else "",
                "opp_score": (opp_c or {}).get("score") if completed else "",
                "player_id": pid, "player": a.get("displayName"),
                "position": (p.get("position") or {}).get("abbreviation"),
                "started": int(starter),
                "sub_on_min": "" if starter or on is None else on,
                "sub_off_min": "" if off is None else off,
                "minutes": minutes,
                "goals": "" if not completed else (g if g is not None else ""),
                "penalty_goals": pens if completed else "",
                "penalty_attempts": max(pens, pen_taken.get(pid, 0)) if completed else "",
                "own_goals": "" if not completed else (stat(p, "ownGoals") if stat(p, "ownGoals") is not None else ""),
                "assists": "" if not completed else (stat(p, "goalAssists") if stat(p, "goalAssists") is not None else ""),
                "shots": "" if not completed or stat(p, "totalShots") is None else stat(p, "totalShots"),
                "shots_on_target": "" if not completed or stat(p, "shotsOnTarget") is None else stat(p, "shotsOnTarget"),
            })
    return rows


def check_scores(rows):
    """Goals by team's players + opponent own goals should equal the team score."""
    from collections import defaultdict
    agg = defaultdict(lambda: [0, 0, None])
    for r in rows:
        if r["status"] != "post":
            continue
        k = (r["event_id"], r["team"])
        agg[k][0] += int(r["goals"] or 0)
        agg[k][1] += int(r["own_goals"] or 0)
        agg[k][2] = (r["team_score"], r["opponent"])
    bad = []
    for (eid, team), (g, og, (score, opp)) in agg.items():
        opp_og = agg.get((eid, opp), [0, 0])[1]
        if score not in (None, "") and g + opp_og != int(score):
            bad.append((eid, team, score, g, opp_og))
    return bad


def daterange(a, b):
    d = a
    while d <= b:
        yield d
        d += dt.timedelta(days=1)


def download(league, start, end, out, raw, include_bench=False, refresh=False):
    start_d, end_d = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    today = dt.datetime.now(dt.timezone.utc).date()
    rows, n_events = [], 0
    # One scoreboard call per calendar month (dates=YYYYMM&limit=500 works; dates=A-B is HTTP 400).
    events = []
    for (y, m) in sorted({(d.year, d.month) for d in daterange(start_d, end_d)}):
        ds = f"{y}{m:02d}"
        current = (y, m) >= (today.year, today.month)
        sb = fetch(f"{BASE}/{league}/scoreboard?dates={ds}&limit=500",
                   os.path.join(raw, f"scoreboard_{ds}.json"), refresh=refresh or current)
        events += [e for e in sb.get("events") or [] if start <= e["date"][:10] <= end]
    for ev in events:
        st = ev["competitions"][0]["status"]["type"]
        if st.get("name") in ("STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_ABANDONED"):
            continue
        n_events += 1
        summary = fetch(f"{BASE}/{league}/summary?event={ev['id']}",
                        os.path.join(raw, f"summary_{ev['id']}.json"),
                        refresh=refresh or not st.get("completed"))
        rows.extend(parse_summary(league, ev, summary, include_bench))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    bad = check_scores(rows)
    print(f"{league}: {n_events} matches, {len(rows)} rows -> {out}", flush=True)
    for b in bad:
        print("  SCORE MISMATCH event/team/score/player_goals/opp_own_goals:", b, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("leagues", nargs="+", help="league codes, optionally followed by START END dates (YYYY-MM-DD)")
    ap.add_argument("--season", type=int, help="season start year, e.g. 2026 for 2026/27 (July to June)")
    ap.add_argument("--out")
    ap.add_argument("--raw", help="cache folder for raw JSON (default data/club/players/raw/<league>)")
    ap.add_argument("--include-bench", action="store_true")
    ap.add_argument("--refresh", action="store_true", help="re-download even if cached (use for today/upcoming)")
    a = ap.parse_args()
    dates = [x for x in a.leagues if re.match(r"\d{4}-\d{2}-\d{2}$", x)]
    leagues = [x for x in a.leagues if x not in dates]
    if a.season:
        start = f"{a.season}-07-01"
        end = min(f"{a.season + 1}-06-30", dt.datetime.now(dt.timezone.utc).date().isoformat())
    elif len(dates) == 2:
        start, end = dates
    else:
        sys.exit("give --season YEAR or START END dates")
    for code in leagues:
        league = ESPN_CODES.get(code, code)
        fd = FD_CODES.get(league, league)
        raw = a.raw or os.path.join(PLAYERS_DIR, "raw", league)
        out = a.out or (os.path.join(PLAYERS_DIR, fd, f"{a.season}.csv") if a.season
                        else os.path.join(PLAYERS_DIR, fd, f"{start}_{end}.csv"))
        download(league, start, end, out, raw, a.include_bench, a.refresh)


if __name__ == "__main__":
    main()
