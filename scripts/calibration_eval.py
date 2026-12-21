#!/usr/bin/env python3
"""
Out-of-sample check of 1X2 calibration and edge-betting.

  calibration season : model trained on everything before it, predicts it;
                       used only to fit the betting blender (model/market weight).
  test period        : model trained on everything before it, predicts it;
                       every number reported comes from here.

Compares the raw model, the bookmaker average and the production betting blender on
log loss, draw calibration by favourite strength, and flat-stake value betting.
"""
from __future__ import annotations
import os
import sys
import argparse
from datetime import datetime
import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from football_predictor.data import build_examples, FEATURE_NAMES, TOP5_CODES, LOWER_DIVISION_CODES
from football_predictor.model import FootballModel
from scripts.walk_forward_backtest import load_all_matches

CLASSES = ["A", "D", "H"]  # LabelEncoder order used by FootballModel


def market_probs(m):
    inv = np.array([1 / m.away_odds, 1 / m.draw_odds, 1 / m.home_odds])
    return inv / inv.sum()


def odds_of(m):
    return np.array([m.away_odds, m.draw_odds, m.home_odds])


def fit_and_predict(examples, train_end, test_start, test_end):
    train = [e for e in examples if e.match.date < train_end]
    test = [e for e in examples if test_start <= e.match.date < test_end]
    model = FootballModel(feature_names=FEATURE_NAMES)
    model.fit(train, fit_markets=False)
    return test, model.predict_result_proba_batch(test), model.predict_dc_result_proba_batch(test), model


def logloss(p, y):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))))


def report(name, p, y, mk, od, thresholds=(0.03, 0.05, 0.10)):
    print(f"\n=== {name} ===")
    print(f"log loss {logloss(p, y):.4f}   accuracy {np.mean(p.argmax(1) == y):.1%}")
    fav = mk[:, [0, 2]].max(1)
    print("  draw calibration by bookmaker favourite strength:")
    print(f"  {'fav prob':10} {'n':>5} {'model D':>8} {'market D':>9} {'actual D':>9}")
    for lo, hi in [(0, .45), (.45, .55), (.55, .65), (.65, .75), (.75, 1.01)]:
        s = (fav >= lo) & (fav < hi)
        if s.sum():
            print(f"  {lo:.2f}-{min(hi,1):.2f}  {s.sum():5d} {p[s,1].mean():8.1%} {mk[s,1].mean():9.1%} {np.mean(y[s]==1):9.1%}")
    for t in thresholds:
        line = f"  bets edge>={t:.0%}:"
        tot_n, tot_pl = 0, 0.0
        for c, lab in enumerate(CLASSES):
            ev = p[:, c] * od[:, c] - 1
            s = ev >= t
            pl = np.sum(np.where(y[s] == c, od[s, c] - 1, -1))
            tot_n += s.sum(); tot_pl += pl
            line += f"  {lab}: {s.sum():4d} bets ROI {pl/max(s.sum(),1):+6.1%} |"
        print(line + f"  ALL: {tot_n} bets ROI {tot_pl/max(tot_n,1):+.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-season", type=int, default=2024, help="start year of calibration season")
    ap.add_argument("--cache", default="calibration_eval_preds.npz", help="where to save out-of-sample predictions")
    ap.add_argument("--with-lower", action="store_true", help="also load second-division history")
    ap.add_argument("--test-leagues", choices=["top5", "lower", "all"], default="top5",
                    help="which leagues to calibrate/test on (lower and all imply --with-lower)")
    args = ap.parse_args()
    if args.test_leagues != "top5":
        args.with_lower = True
    test_codes = {"top5": TOP5_CODES, "lower": LOWER_DIVISION_CODES,
                  "all": TOP5_CODES + LOWER_DIVISION_CODES}[args.test_leagues]
    cs = args.calib_season
    calib_start, test_start, test_end = datetime(cs, 7, 1), datetime(cs + 1, 7, 1), datetime(2100, 1, 1)

    matches = load_all_matches(include_lower=args.with_lower)
    examples, _ = build_examples(matches)
    examples = [e for e in examples if e.result_target in CLASSES
                and e.match.home_odds and e.match.draw_odds and e.match.away_odds]

    # Train on every loaded league; calibrate and test only on the chosen ones.
    print(f"\n### Calibration model: train < {calib_start.date()}, predict {cs}/{cs+1}")
    cal_ex, cal_p, cal_dc, _ = fit_and_predict(examples, calib_start, calib_start, test_start)
    print(f"\n### Test model: train < {test_start.date()}, predict {test_start.date()} onwards")
    tst_ex, tst_p, tst_dc, tst_model = fit_and_predict(examples, test_start, test_start, test_end)
    keep = lambda ex: np.array([e.match.league_code in test_codes for e in ex], dtype=bool)
    kc, kt = keep(cal_ex), keep(tst_ex)
    cal_ex, cal_p, cal_dc = [e for e, k in zip(cal_ex, kc) if k], cal_p[kc], cal_dc[kc]
    tst_ex, tst_p, tst_dc = [e for e, k in zip(tst_ex, kt) if k], tst_p[kt], tst_dc[kt]

    y_cal = np.array([CLASSES.index(e.result_target) for e in cal_ex])
    y_tst = np.array([CLASSES.index(e.result_target) for e in tst_ex])
    mk_cal = np.array([market_probs(e.match) for e in cal_ex])
    mk_tst = np.array([market_probs(e.match) for e in tst_ex])
    od_tst = np.array([odds_of(e.match) for e in tst_ex])
    print(f"\ncalibration matches {len(cal_ex)}, test matches {len(tst_ex)}")

    report("Bookmaker average (margin removed)", mk_tst, y_tst, mk_tst, od_tst)
    report("Raw result model", tst_p, y_tst, mk_tst, od_tst)
    report("Dixon-Coles score model", tst_dc, y_tst, mk_tst, od_tst)
    # Production betting blender: fit on the calibration season's
    # out-of-sample predictions exactly as train.py does.
    np.savez(args.cache, cal_p=cal_p, cal_dc=cal_dc, mk_cal=mk_cal, y_cal=y_cal,
             tst_p=tst_p, tst_dc=tst_dc, mk_tst=mk_tst, od_tst=od_tst, y_tst=y_tst)
    print(f"(predictions cached to {args.cache})")
    w = tst_model.fit_bet_blender(cal_p, mk_cal, y_cal)
    p_bet = FootballModel.log_pool(tst_p, mk_tst, w)
    report(f"Betting blender (production log pool, model weight {w:.2f})", p_bet, y_tst, mk_tst, od_tst)
    # Same filter predict.py applies: home/away only, odds <= 6.
    for t in (0.05, 0.10):
        pl, n = 0.0, 0
        for c in (0, 2):
            s = (p_bet[:, c] * od_tst[:, c] - 1 >= t) & (od_tst[:, c] <= 6)
            n += s.sum(); pl += np.sum(np.where(y_tst[s] == c, od_tst[s, c] - 1, -1))
        print(f"  home/away only, odds<=6, edge>={t:.0%}: {n} bets, P/L {pl:+.1f} units, ROI {pl/max(n,1):+.1%}")
    # What predict.py lists: any outcome, blended edge >= 3%, odds <= 6.
    for t in (0.03, 0.05):
        s_ = (p_bet * od_tst - 1 >= t) & (od_tst <= 6)
        n = int(s_.sum()); won = (y_tst[:, None] == np.arange(3)) & s_
        pl = float(np.sum(np.where(won, od_tst - 1, 0)) - (n - won.sum()))
        print(f"  predict.py filter (any outcome, odds<=6) edge>={t:.0%}: {n} bets, P/L {pl:+.1f} units, ROI {pl/max(n,1):+.1%}")

    # Blend vs market log loss with a paired bootstrap, overall and per league.
    rng = np.random.default_rng(0)
    d = (-np.log(mk_tst[np.arange(len(y_tst)), y_tst])) - (-np.log(p_bet[np.arange(len(y_tst)), y_tst]))
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print(f"\nBlend beats market by {d.mean():+.4f} log loss per match "
          f"(95% CI {np.percentile(boots, 2.5):+.4f} to {np.percentile(boots, 97.5):+.4f}; positive = blend better)")
    codes = np.array([e.match.league_code for e in tst_ex])
    print(f"  {'league':6} {'n':>5} {'market':>8} {'raw':>8} {'blend':>8} {'blend-mkt':>10}")
    for c in sorted(set(codes)):
        s_ = codes == c
        ll = lambda p: -np.mean(np.log(p[np.arange(len(y_tst)), y_tst][s_]))
        print(f"  {c:6} {s_.sum():5d} {ll(mk_tst):8.4f} {ll(tst_p):8.4f} {ll(p_bet):8.4f} {d[s_].mean():+10.4f}")

if __name__ == "__main__":
    main()
