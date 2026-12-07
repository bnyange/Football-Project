#!/usr/bin/env python3
"""
Out-of-sample check of the over/under 2.5 goals market: model vs bookmakers vs
the betting blend (model^w x market^(1-w)), using the same protocol as
calibration_eval.py:

  calibration season : model trained on everything before it, predicts it;
                       used only to fit the blend weight w.
  test period        : model trained on everything before it, predicts it;
                       every number reported comes from here.

Usage:  python -m scripts.ou_eval [--test-leagues top5|lower|all] [--calib-season 2024]
"""
from __future__ import annotations
import os
import sys
import argparse
from datetime import datetime
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from football_predictor.data import build_examples, FEATURE_NAMES, TOP5_CODES, LOWER_DIVISION_CODES
from football_predictor.model import FootballModel
from scripts.walk_forward_backtest import load_all_matches


def binll(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def fit_and_predict(examples, train_end, test_start, test_end, codes):
    train = [e for e in examples if e.match.date < train_end]
    test = [e for e in examples if test_start <= e.match.date < test_end
            and e.match.league_code in codes and e.match.over25_odds and e.match.under25_odds]
    model = FootballModel(feature_names=FEATURE_NAMES)
    model.fit(train, fit_markets=True)
    return test, model.predict_o25_batch(test), model


def bets(p_over, ex, y, thr, best, max_odds=6.0):
    """Flat 1-unit bets on over or under where blended edge >= thr."""
    n, pl, won = 0, 0.0, 0
    for p, e, yo in zip(p_over, ex, y):
        m = e.match
        for side, prob, odds, hit in (("O", p, m.over25_best if best else m.over25_odds, yo == 1),
                                      ("U", 1 - p, m.under25_best if best else m.under25_odds, yo == 0)):
            if odds and odds <= max_odds and prob * odds - 1 >= thr:
                n += 1; won += hit; pl += (odds - 1) if hit else -1
    return n, won, pl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-season", type=int, default=2024)
    ap.add_argument("--test-leagues", choices=["top5", "lower", "all"], default="top5")
    args = ap.parse_args()
    codes = {"top5": TOP5_CODES, "lower": LOWER_DIVISION_CODES, "all": TOP5_CODES + LOWER_DIVISION_CODES}[args.test_leagues]
    cs = args.calib_season
    calib_start, test_start, test_end = datetime(cs, 7, 1), datetime(cs + 1, 7, 1), datetime(2100, 1, 1)

    matches = load_all_matches(include_lower=args.test_leagues != "top5")
    examples, _ = build_examples(matches)
    examples = [e for e in examples if e.result_target in ("H", "D", "A")]

    print(f"\n### Calibration model: train < {calib_start.date()}, predict {cs}/{cs + 1}")
    cal_ex, cal_p, _ = fit_and_predict(examples, calib_start, calib_start, test_start, codes)
    print(f"\n### Test model: train < {test_start.date()}, predict {test_start.date()} onwards")
    tst_ex, tst_p, model = fit_and_predict(examples, test_start, test_start, test_end, codes)

    over = lambda ex: np.array([int(e.match.home_goals + e.match.away_goals > 2) for e in ex])
    y_cal, y_tst = over(cal_ex), over(tst_ex)
    mk_cal, mk_tst = FootballModel.o25_market_batch(cal_ex), FootballModel.o25_market_batch(tst_ex)
    w = model.fit_ou_blender(cal_p, mk_cal, y_cal)
    blend = FootballModel.log_pool(FootballModel._binary(tst_p), FootballModel._binary(mk_tst), w)[:, 1]

    print(f"\nOver/under 2.5 - test leagues: {args.test_leagues}; calibration matches {len(cal_ex)}, test matches {len(tst_ex)}")
    print(f"Blend weight fit on the calibration season: model {w:.2f}, market {1 - w:.2f}")
    print(f"Actual over-2.5 rate {y_tst.mean():.1%}   market {mk_tst.mean():.1%}   model {tst_p.mean():.1%}   blend {blend.mean():.1%}\n")
    print(f"{'':28} {'log loss':>9} {'Brier':>8} {'accuracy':>9}")
    for name, p in (("Bookmakers (margin removed)", mk_tst), ("Raw model", tst_p), (f"Blend (w={w:.2f})", blend)):
        print(f"{name:28} {binll(p, y_tst).mean():9.4f} {np.mean((p - y_tst) ** 2):8.4f} {np.mean((p > .5) == y_tst):9.1%}")

    rng = np.random.default_rng(0)
    for name, p in (("Raw model", tst_p), ("Blend", blend)):
        d = binll(mk_tst, y_tst) - binll(p, y_tst)
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        print(f"{name} vs market: {d.mean():+.4f} per match (95% CI {np.percentile(b, 2.5):+.4f} to {np.percentile(b, 97.5):+.4f}; positive = better than market)")

    codes_arr = np.array([e.match.league_code for e in tst_ex])
    print(f"\n  {'league':6} {'n':>5} {'market':>8} {'raw':>8} {'blend':>8} {'blend-mkt':>10}")
    for c in sorted(set(codes_arr)):
        s = codes_arr == c
        lm, lr, lb = (binll(p[s], y_tst[s]).mean() for p in (mk_tst, tst_p, blend))
        print(f"  {c:6} {s.sum():5d} {lm:8.4f} {lr:8.4f} {lb:8.4f} {lm - lb:+10.4f}")

    print("\nFlat-stake value bets (odds <= 6):")
    for name, p in (("Raw model", tst_p), ("Blend", blend)):
        for thr in (0.03, 0.05):
            for best in (False, True):
                n, won, pl = bets(p, tst_ex, y_tst, thr, best)
                print(f"  {name:9} edge>={thr:.0%} at {'best' if best else 'avg '} price: {n:5d} bets, {won:5d} won, P/L {pl:+7.1f}u, ROI {pl / max(n, 1):+.1%}")


if __name__ == "__main__":
    main()
