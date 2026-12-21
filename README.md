# Football Match Outcome Prediction Engine

A machine-learning system that predicts football match outcomes for Europe's top five leagues
(Premier League, La Liga, Bundesliga, Serie A, Ligue 1). For each fixture it estimates calibrated
probabilities for the match result, goal markets (over 1.5 / 2.5, both teams to score, each team to
score) and the most likely scorelines.

## Results

Validated with a strictly chronological **5-season walk-forward backtest** (train on all earlier
seasons, test on the next, never look ahead):

| Metric | Value |
|---|---|
| Training history | 23,000+ matches |
| Out-of-sample test matches | 8,300+ |
| Accuracy on high-confidence predictions | 78% |
| Result accuracy, draws excluded | ~71% |

A separate World Cup 2026 model was recalibrated after an audit, cutting 1X2 log-loss by 26%
(1.20 → 0.90) at unchanged accuracy.

## How it works

```
data sources ──► feature pipeline ──► stacked ensemble ──► calibrated probabilities
(results, xG,     (~150 features,      (XGBoost + Random     (result, goals,
 Elo, squads,      time-aware, no        Forest + Logistic     scorelines)
 injuries)         leakage)              Regression)
```

**Feature engineering** (`football_predictor/data.py`)
- Rolling team state built in strict date order: Elo with a dynamic K-factor and home/away splits,
  xG and non-penalty xG moving averages, form, clean sheets, pressing intensity (PPDA), fatigue,
  league-table pressure.
- Squad value and wages, injury and absence impact, referee tendencies, head-to-head history.
- Exponential recency weighting (recent matches up to 4× weight).
- Team names canonicalised across sources (football-data.co.uk, FBref, Understat, ClubElo,
  Transfermarkt, SofaScore).

**Model** (`football_predictor/model.py`)
- Result: `StackingClassifier` (XGBoost + Random Forest → Logistic Regression), isotonic-calibrated,
  with `TimeSeriesSplit` so no fold ever trains on the future. Hyperparameters tuned with Optuna
  (`scripts/tune.py`) to minimise log-loss.
- Goals: two XGBoost Poisson-style regressors (home and away expected goals) feeding a
  Dixon-Coles-corrected score matrix.
- Goal markets: per-market stacked models blended with the Poisson probabilities.

**Validation** (`scripts/walk_forward_backtest.py`)
- Expanding-window walk-forward across five seasons; reports accuracy, log-loss and Brier score per
  season and per league, plus accuracy by confidence tier.

## Project layout

```
football_predictor/   core library: data loading, features, model, rule-based adjustments
train.py              train the model and report out-of-sample metrics
predict.py            predict upcoming fixtures (leakage-safe: history is cut at the fixture date)
scripts/              data download/enrichment, feature pruning, tuning, walk-forward backtest
tests/                checks for the individual data sources
data/                 input data (not committed; see data/README.md)
```

## Usage

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 1. fetch data (see data/README.md), then
python train.py                                # trains and saves models/club/model.pkl
python predict.py --match "Arsenal vs Chelsea" # single match
python predict.py --limit 10                   # next fixtures from data/club/fixtures.csv
python scripts/walk_forward_backtest.py        # 5-season out-of-sample evaluation
```

Example output:

```
Everton vs Coventry
Top scorelines: 1-1 (10.8%), 1-0 (10.6%), 2-1 (9.9%), 2-0 (9.7%), 3-1 (6.0%)
Result
          Home win                      65.1%
          Draw                          22.4%
          Away win                      12.5%
Goals (expected: 1.83 - 1.02)
          Over 1.5                      78.8%
          Over 2.5                      51.5%
          Both teams score              53.2%
```

## Value bets and closing-line tracking

The raw model is not sharper than the bookmakers on its own, so its probabilities are never compared
with odds directly. `predict.py` instead uses a **betting blend**, `model^w × market^(1−w)`, where the
weight `w` is fit by `train.py` on predictions for a season the model did not train on. Edges are
judged at the best price across bookmakers (`MaxH`/`MaxD`/`MaxA` in football-data.co.uk fixture
files), and every value bet is appended to `data/club/bet_log.csv`.

```bash
python predict.py --fetch-live                 # upcoming fixtures, value bets logged
python scripts/clv_report.py                   # after the games: closing-line value and P/L
python -m scripts.calibration_eval             # out-of-sample check: model vs market vs blend
```

Out of sample (2,325 top-five matches from July 2025, football-data.co.uk results and odds only):

| | 1X2 log loss |
|---|---|
| Bookmaker average (margin removed) | 0.9730 |
| Raw model | 0.9739 |
| Betting blend (w = 0.30) | **0.9719** |

The blend's margin over the market is small (95% bootstrap interval −0.0003 to +0.0025 per match),
so judge it by closing-line value over 100+ logged bets, not by short-run profit.

Markets and leagues tested the same way and found **not** to beat the bookmakers (Dec 2026):

| Test (out of sample from July 2025) | Matches | Market | Model | Blend |
|---|---|---|---|---|
| 1X2, second divisions (`calibration_eval --test-leagues lower`) | 2,728 | 1.0339 | 1.0357 | 1.0341 |
| Over/under 2.5, top five (`ou_eval`) | 2,325 | 0.6712 | 0.6775 | 0.6712 (w = 0) |
| Over/under 2.5, second divisions (`ou_eval --test-leagues lower`) | 2,728 | 0.6838 | 0.6860 | 0.6838 (w = 0) |

Real Understat xG (2017/18-2025/26, `scripts/download_understat_xg.py`, enabled with
`FP_USE_UNDERSTAT=1`) also did not help: on 2025/26 the raw model scored 0.9768 with it vs 0.9763 with
the shots-on-target proxy, and the blend 0.9757 vs 0.9751. The proxy stays the default.

The over/under blend weight comes out at zero, so `predict.py` lists no over/under value bets
unless a retrained model earns a weight of at least 0.05.

### Live prices from The Odds API

football-data.co.uk's fixture file carries only a handful of bookmakers and no closing prices until
after the weekend. [The Odds API](https://the-odds-api.com) fills both gaps. It is used for prices
only and never as a model feature:

```bash
export ODDS_API_KEY=...                        # key from the-odds-api.com (free plan available)
python scripts/odds_snapshot.py --check        # confirm the league keys (free)
python predict.py --fetch-live --odds-api      # edges judged at the best price across UK/EU books
python scripts/odds_snapshot.py                # run shortly before kick-off: saves closing odds
python scripts/clv_report.py                   # CLV from football-data, else from the snapshot
```

- `predict.py --odds-api` prints the best price per outcome and the bookmaker offering it, and logs
  that bookmaker in `best_book`. Raw responses are kept in `data/club/odds_snapshots/`.
- `odds_snapshot.py` keeps one row per match in `data/club/odds_closing.csv` and only updates matches
  that have not kicked off, so the last run before kick-off is the closing line. `--btts` also saves
  both-teams-to-score odds (one extra request per match) so that market can be tested later.
- Cost: markets × regions credits per league, so 4 per league with the defaults (`h2h,totals` over
  `uk,eu`). `--odds-regions uk` halves it.

### Second divisions

`predict.py` also predicts the Championship, Segunda, 2. Bundesliga, Serie B and Ligue 2 when the
fixture file has them, using a separate model trained on all ten leagues:

```bash
python train.py --with-lower                   # saves models/club/model_lower.pkl
```

No value bets are listed for these leagues, because the blend did not beat the market there out of
sample (table above). `--no-lower` skips them.

### Goalscorers

`predict.py --scorers` lists each team's likeliest anytime goalscorers. The team's expected goals are
shared out by each player's recent shots and expected minutes, with penalties going to the usual taker.
`--lineups` uses ESPN's confirmed XIs, usually out about an hour before kick-off.

```bash
python scripts/refresh.py                      # results, fixtures and player data, all ten leagues
python predict.py --fixtures data/club/fixtures_live.csv --scorers --lineups
python scripts/scorer_backtest.py              # out-of-sample check
```

Weights were tuned on January-June 2026 and tested on 2026/27 (724 top-five matches, team goals taken
from pre-match odds): log loss 0.1887 the day before and 0.1807 with the XI known, vs 0.1988 for a
past-goals-only baseline. Players rated 20-30% scored 23.8% of the time. With the same weights the
second divisions (931 matches) gave 0.1871 and 0.1799, vs 0.1994 for the baseline. `refresh.py` also fills in finished games
football-data.co.uk has not published yet, using ESPN scores and shots. The probabilities have not
been compared with bookmakers' scorer odds. ESPN's API is unofficial and may change.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · Optuna · SciPy

## Author

Blaise Mbogho · [mbogho.vercel.app](https://mbogho.vercel.app) · [LinkedIn](https://www.linkedin.com/in/blaisembogho/)
