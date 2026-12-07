from __future__ import annotations
import pickle
import numpy as np
import warnings
from xgboost import XGBClassifier, XGBRegressor
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from scipy.stats import poisson
from football_predictor.data import FEATURE_NAMES, Example

# Suppress sklearn future warnings about penalty= syntax
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.calibration")


class ScaledLogisticRegression(LogisticRegression):
    """
    LogisticRegression with internal StandardScaler pipeline.
    WHY: Football features span huge dynamic ranges (squad values €10^8 vs xG 10^0 vs Elo 10^3).
    Without scaling, L2-regularized LogisticRegression over-penalizes small features
    and triggers solver convergence warnings. Subclassing LogisticRegression ensures
    seamless compatibility with StackingClassifier, CalibratedClassifierCV, and sample_weight.
    """
    def fit(self, X, y, sample_weight=None):
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X)
        super().fit(X_scaled, y, sample_weight=sample_weight)
        return self

    def predict(self, X):
        X_scaled = self.scaler_.transform(X)
        return super().predict(X_scaled)

    def predict_proba(self, X):
        X_scaled = self.scaler_.transform(X)
        return super().predict_proba(X_scaled)

# ---------------------------------------------------------------------------
# CHANGE 1: TimeSeriesSplit instead of random cv=5
# WHY: Random k-fold lets future matches leak into calibration training,
#      which inflates in-sample accuracy. TimeSeriesSplit respects time order.
# ---------------------------------------------------------------------------
_TS_SPLIT = TimeSeriesSplit(n_splits=5)
_TRAIN_N_JOBS = 1

# ---------------------------------------------------------------------------
# CHANGE 2: Removed penalty="l2" from all LogisticRegression calls
# WHY: sklearn 1.8+ deprecated penalty="l2" as an explicit argument.
#      The default is already L2 so removing it is identical behaviour
#      but eliminates hundreds of FutureWarning lines during training.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Dixon-Coles low-score correlation correction.
# WHY: the goal markets (o15/o25/o35/btts/h_score/a_score/h_o15/a_o15) were
# derived from *independent* Poisson products (e.g. BTTS =
# (1-P(h=0))*(1-P(a=0))), which assumes home and away goals are uncorrelated.
# Real football has a well-documented negative correlation concentrated at
# low scores (0-0, 1-0, 0-1, 1-1 all happen more than independence predicts).
# This is the same correction already validated on this project's
# international World Cup model. rho is fit once per training run via a
# 1-D grid search maximizing the adjusted Poisson log-likelihood on the
# training data - not a hand-picked constant.
# ---------------------------------------------------------------------------
_MAX_GOALS_DC = 8

def _dc_joint_pmf(lam_h: float, lam_a: float, rho: float, max_goals: int = _MAX_GOALS_DC) -> np.ndarray:
    x = np.arange(max_goals + 1)
    p_h = poisson.pmf(x, lam_h)
    p_a = poisson.pmf(x, lam_a)
    pmf = np.outer(p_h, p_a)
    pmf[0, 0] *= max(0.0, 1.0 - lam_h * lam_a * rho)
    pmf[1, 0] *= max(0.0, 1.0 + lam_a * rho)
    pmf[0, 1] *= max(0.0, 1.0 + lam_h * rho)
    pmf[1, 1] *= max(0.0, 1.0 - rho)
    total = pmf.sum()
    if total > 0:
        pmf /= total
    return pmf

def _dc_log_likelihood(rho: float, lam_h: np.ndarray, lam_a: np.ndarray, goals_h: np.ndarray, goals_a: np.ndarray) -> float:
    gh_c = np.minimum(goals_h, 1)
    ga_c = np.minimum(goals_a, 1)
    adj = np.ones_like(lam_h)
    m00 = (gh_c == 0) & (ga_c == 0)
    m10 = (gh_c == 1) & (ga_c == 0)
    m01 = (gh_c == 0) & (ga_c == 1)
    m11 = (gh_c == 1) & (ga_c == 1)
    adj[m00] = 1.0 - lam_h[m00] * lam_a[m00] * rho
    adj[m10] = 1.0 + lam_a[m10] * rho
    adj[m01] = 1.0 + lam_h[m01] * rho
    adj[m11] = 1.0 - rho
    adj = np.clip(adj, 1e-6, None)
    base_ll = poisson.logpmf(goals_h, lam_h) + poisson.logpmf(goals_a, lam_a)
    return float(np.sum(base_ll + np.log(adj)))

def _fit_dc_rho(lam_h: np.ndarray, lam_a: np.ndarray, goals_h: np.ndarray, goals_a: np.ndarray) -> float:
    candidates = np.linspace(-0.30, 0.10, 41)
    lls = [_dc_log_likelihood(r, lam_h, lam_a, goals_h, goals_a) for r in candidates]
    return float(candidates[int(np.argmax(lls))])

def _market_prob_from_pmf(pmf: np.ndarray, market_key: str) -> float:
    max_goals = pmf.shape[0] - 1
    totals = np.add.outer(np.arange(max_goals + 1), np.arange(max_goals + 1))
    if market_key == "o15":     return float(pmf[totals > 1.5].sum())
    if market_key == "o25":     return float(pmf[totals > 2.5].sum())
    if market_key == "o35":     return float(pmf[totals > 3.5].sum())
    if market_key == "btts":    return float(1.0 - pmf[0, :].sum() - pmf[:, 0].sum() + pmf[0, 0])
    if market_key == "h_score": return float(1.0 - pmf[0, :].sum())
    if market_key == "a_score": return float(1.0 - pmf[:, 0].sum())
    if market_key == "h_o15":   return float(pmf[np.arange(max_goals + 1) > 1.5, :].sum())
    if market_key == "a_o15":   return float(pmf[:, np.arange(max_goals + 1) > 1.5].sum())
    return 0.5

class FootballModel:
    def __init__(self, feature_names: list[str] | None = None):
        self.label_encoder = LabelEncoder()
        self.feature_names = feature_names or FEATURE_NAMES
        self.rho = 0.0  # Dixon-Coles low-score correlation, fit in `fit()`

        # --- Result model base learners (Optuna-optimised params kept) ---
        xgb_res = XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.0066,
            min_child_weight=20,
            gamma=0.74,
            reg_alpha=3.39,
            reg_lambda=15.52,
            subsample=0.74,
            colsample_bytree=0.88,
            n_jobs=_TRAIN_N_JOBS,
            random_state=42,
            tree_method="hist",
            eval_metric="mlogloss",
            verbosity=0,
        )

        rf_res = RandomForestClassifier(
            n_estimators=100,
            max_depth=9,
            min_samples_leaf=25,
            max_features="sqrt",
            n_jobs=_TRAIN_N_JOBS,
            random_state=42,
        )

        # penalty removed (default is L2), C kept low for regularisation, features standard-scaled
        lr_res = ScaledLogisticRegression(C=0.005, max_iter=10000, solver="saga", random_state=42)

        # CHANGE 1 applied: cv=_TS_SPLIT instead of cv=5
        self.result_model = CalibratedClassifierCV(
            StackingClassifier(
                estimators=[("xgb", xgb_res), ("rf", rf_res), ("lr", lr_res)],
                final_estimator=ScaledLogisticRegression(C=0.5, max_iter=10000, solver="saga"),
                cv=3,
                n_jobs=_TRAIN_N_JOBS,
            ),
            method="isotonic",
            cv=_TS_SPLIT,
            n_jobs=_TRAIN_N_JOBS,
        )

        # --- Poisson goal regressors ---
        self.home_goal_model = XGBRegressor(
            n_estimators=250, max_depth=4, learning_rate=0.01,
            n_jobs=_TRAIN_N_JOBS, random_state=42, early_stopping_rounds=30,
        )
        self.away_goal_model = XGBRegressor(
            n_estimators=250, max_depth=4, learning_rate=0.01,
            n_jobs=_TRAIN_N_JOBS, random_state=42, early_stopping_rounds=30,
        )

        # --- Market sub-models ---
        self.markets = ["o15", "o25", "o35", "btts", "h_score", "a_score", "h_o15", "a_o15"]
        self.sub_model_params = {
            "o15":     {"n_estimators": 50, "max_depth": 2, "min_child_weight": 10, "lr": 0.03},
            "o25":     {"n_estimators": 50, "max_depth": 3, "min_child_weight": 8,  "lr": 0.02},
            "o35":     {"n_estimators": 50, "max_depth": 4, "min_child_weight": 6,  "lr": 0.01},
            "btts":    {"n_estimators": 50, "max_depth": 3, "min_child_weight": 6,  "lr": 0.02},
            "h_score": {"n_estimators": 50, "max_depth": 2, "min_child_weight": 10, "lr": 0.03},
            "a_score": {"n_estimators": 50, "max_depth": 3, "min_child_weight": 8,  "lr": 0.02},
            "h_o15":   {"n_estimators": 50, "max_depth": 4, "min_child_weight": 6,  "lr": 0.01},
            "a_o15":   {"n_estimators": 50, "max_depth": 4, "min_child_weight": 6,  "lr": 0.01},
        }
        self.sub_models = {m: None for m in self.markets}
        self.market_blenders = {
            m: LogisticRegression(C=1.0, max_iter=10000, solver="saga")
            for m in self.markets
        }

        # --- DNB model (same Optuna params as result model) ---
        xgb_dnb = XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.0066,
            min_child_weight=20,
            gamma=0.74,
            reg_alpha=3.39,
            reg_lambda=15.52,
            subsample=0.74,
            colsample_bytree=0.88,
            n_jobs=_TRAIN_N_JOBS,
            random_state=42,
            tree_method="hist",
            eval_metric="mlogloss",
            verbosity=0,
        )
        rf_dnb = RandomForestClassifier(
            n_estimators=100,
            max_depth=9,
            min_samples_leaf=25,
            max_features="sqrt",
            n_jobs=_TRAIN_N_JOBS,
            random_state=42,
        )
        lr_dnb = ScaledLogisticRegression(C=0.005, max_iter=10000, solver="saga", random_state=42)

        self.dnb_model = CalibratedClassifierCV(
            StackingClassifier(
                estimators=[("xgb", xgb_dnb), ("rf", rf_dnb), ("lr", lr_dnb)],
                final_estimator=ScaledLogisticRegression(C=1.56, max_iter=10000, solver="saga"),
                cv=3,
                n_jobs=_TRAIN_N_JOBS,
            ),
            method="isotonic",
            cv=3,
            n_jobs=_TRAIN_N_JOBS,
        )

    # -----------------------------------------------------------------------
    def _make_sub_model(self, market_key: str, scale_pos_weight: float):
        # CHANGE 3: Don't over-reweight majority-class markets.
        # WHY: o15 hits ~75% of the time naturally; applying scale_pos_weight
        #      pushes every prediction toward "yes", collapsing the model.
        #      h_score has the same issue (~78% base rate).
        if market_key in ("o15", "h_score", "a_score"):
            scale_pos_weight = 1.0

        params = self.sub_model_params[market_key]
        xgb = XGBClassifier(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=params["lr"],
            min_child_weight=params["min_child_weight"],
            reg_alpha=0.4,
            reg_lambda=12.0,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            n_jobs=_TRAIN_N_JOBS,
            random_state=42,
            tree_method="hist",
            eval_metric="logloss",
            verbosity=0,
        )
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            n_jobs=_TRAIN_N_JOBS,
            random_state=42,
        )
        lr = ScaledLogisticRegression(C=0.01, max_iter=10000, solver="saga", random_state=42)

        return CalibratedClassifierCV(
            StackingClassifier(
                estimators=[("xgb", xgb), ("rf", rf), ("lr", lr)],
                final_estimator=ScaledLogisticRegression(C=0.1, max_iter=10000, solver="saga"),
                cv=3,
                n_jobs=_TRAIN_N_JOBS,
            ),
            # Was sigmoid - the result_model and dnb_model already use isotonic
            # elsewhere in this file, but these per-market sub-models (o25,
            # btts, etc.) were left on sigmoid. A/B tested isotonic vs sigmoid
            # on the result model with the current ~11,600-example training
            # set (too little data for isotonic used to be the risk; that's
            # no longer true) - isotonic won on accuracy, log-loss, and Brier
            # simultaneously. Applying the same change here.
            method="isotonic",
            cv=3,
            n_jobs=_TRAIN_N_JOBS,
        )

    # -----------------------------------------------------------------------
    def fit(self, examples: list[Example], feature_names: list[str] | None = None, fit_markets: bool = True):
        if feature_names:
            self.feature_names = feature_names

        from sklearn.model_selection import train_test_split

        X = np.array([[ex.features[n] for n in self.feature_names] for ex in examples])
        weights = np.array([ex.weight for ex in examples])
        y_res = self.label_encoder.fit_transform([ex.result_target for ex in examples])

        # Split: 90% train+ES, 10% blending
        (X_train_full, X_blend,
         weights_train_full, weights_blend,
         examples_train_full, examples_blend) = train_test_split(
            X, weights, examples, test_size=0.1, random_state=42
        )

        # Further split train_full for early-stopping eval set
        y_h_train = np.array([ex.match.home_goals for ex in examples_train_full])
        y_a_train = np.array([ex.match.away_goals for ex in examples_train_full])

        X_tr, X_es, y_h_tr, y_h_es, y_a_tr, y_a_es, w_tr, w_es = train_test_split(
            X_train_full, y_h_train, y_a_train, weights_train_full,
            test_size=0.1111, random_state=42,
        )

        # --- Result model ---
        print(f"🚀 Training Result Stacked Ensemble on {len(X_train_full)} matches...")
        y_res_train_full = self.label_encoder.transform(
            [ex.result_target for ex in examples_train_full]
        )
        self.result_model.fit(X_train_full, y_res_train_full,
                              sample_weight=weights_train_full)

        # --- Goal regressors ---
        print("🚀 Training Poisson Goal Regressors with Early Stopping...")
        self.home_goal_model.fit(
            X_tr, y_h_tr, sample_weight=w_tr,
            eval_set=[(X_es, y_h_es)],
            sample_weight_eval_set=[w_es],
            verbose=False,
        )
        self.away_goal_model.fit(
            X_tr, y_a_tr, sample_weight=w_tr,
            eval_set=[(X_es, y_a_es)],
            sample_weight_eval_set=[w_es],
            verbose=False,
        )

        # --- Dixon-Coles rho (low-score correlation) ---
        lam_h_tr = np.maximum(0.1, self.home_goal_model.predict(X_tr))
        lam_a_tr = np.maximum(0.1, self.away_goal_model.predict(X_tr))
        self.rho = _fit_dc_rho(lam_h_tr, lam_a_tr, y_h_tr, y_a_tr)
        print(f"🚀 Fit Dixon-Coles rho = {self.rho:.4f} on {len(y_h_tr)} matches...")

        # --- DNB model ---
        dnb_ex = [ex for ex in examples_train_full if ex.dnb_target is not None]
        if dnb_ex:
            print(f"🚀 Training DNB Model on {len(dnb_ex)} matches...")
            X_dnb = np.array([[ex.features[n] for n in self.feature_names] for ex in dnb_ex])
            y_dnb = np.array([ex.dnb_target for ex in dnb_ex])
            w_dnb = np.array([ex.weight for ex in dnb_ex])
            self.dnb_model.fit(X_dnb, y_dnb, sample_weight=w_dnb)

        if not fit_markets:
            return

        # --- Market sub-models ---
        def get_target(m_key, ex):
            h, a = ex.match.home_goals, ex.match.away_goals
            if m_key == "o15":    return 1 if (h + a) > 1.5 else 0
            if m_key == "o25":    return 1 if (h + a) > 2.5 else 0
            if m_key == "o35":    return 1 if (h + a) > 3.5 else 0
            if m_key == "btts":   return 1 if (h > 0 and a > 0) else 0
            if m_key == "h_score": return 1 if h > 0 else 0
            if m_key == "a_score": return 1 if a > 0 else 0
            if m_key == "h_o15":  return 1 if h > 1.5 else 0
            if m_key == "a_o15":  return 1 if a > 1.5 else 0
            return 0

        for m in self.markets:
            y_sub = np.array([get_target(m, ex) for ex in examples_train_full])
            positives = int(y_sub.sum())
            negatives = int(len(y_sub) - positives)
            spw = max(negatives / positives, 1.0) if positives else 1.0
            self.sub_models[m] = self._make_sub_model(m, spw)
            # Use effective spw after _make_sub_model may have reset it
            effective_spw = 1.0 if m in ("o15", "h_score", "a_score") else spw
            class_weights = np.where(y_sub == 1, effective_spw, 1.0)
            self.sub_models[m].fit(
                X_train_full, y_sub,
                sample_weight=weights_train_full * class_weights,
            )

        # --- Adaptive blenders ---
        print(f"🚀 Training Adaptive Market Blenders on {len(X_blend)} matches...")
        h_lambdas = np.maximum(0.1, self.home_goal_model.predict(X_blend))
        a_lambdas = np.maximum(0.1, self.away_goal_model.predict(X_blend))
        # One Dixon-Coles-corrected joint pmf per match, shared across all
        # markets below (was: independent-Poisson products computed
        # separately per market, recomputing lambdas each time too).
        pmfs = [_dc_joint_pmf(hl, al, self.rho) for hl, al in zip(h_lambdas, a_lambdas)]

        for m in self.markets:
            y_blend = np.array([get_target(m, ex) for ex in examples_blend])
            class_probs = self.sub_models[m].predict_proba(X_blend)[:, 1]
            pois_probs = np.array([_market_prob_from_pmf(pmf, m) for pmf in pmfs])

            X_meta = np.column_stack([class_probs, pois_probs])
            self.market_blenders[m].fit(X_meta, y_blend, sample_weight=weights_blend)

    # -----------------------------------------------------------------------
    # Prediction helpers (unchanged from original)
    # -----------------------------------------------------------------------
    def predict_goal_lambdas(self, features: dict[str, float]) -> tuple[float, float]:
        X = np.array([[features[n] for n in self.feature_names]])
        return (
            max(0.1, float(self.home_goal_model.predict(X)[0])),
            max(0.1, float(self.away_goal_model.predict(X)[0])),
        )

    def predict_result_proba(self, features: dict[str, float]) -> np.ndarray:
        X = np.array([[features[n] for n in self.feature_names]])
        return self.result_model.predict_proba(X)[0]

    def predict_market_proba(self, market_key: str, features: dict[str, float]) -> float:
        if market_key not in self.sub_models:
            return 0.5
        X = np.array([[features[n] for n in self.feature_names]])
        class_prob = float(self.sub_models[market_key].predict_proba(X)[0][1])

        h_lambda = max(0.1, float(self.home_goal_model.predict(X)[0]))
        a_lambda = max(0.1, float(self.away_goal_model.predict(X)[0]))

        pmf = _dc_joint_pmf(h_lambda, a_lambda, self.rho)
        pois_prob = _market_prob_from_pmf(pmf, market_key)

        X_meta = np.array([[class_prob, pois_prob]])
        return float(self.market_blenders[market_key].predict_proba(X_meta)[0][1])

    def predict_dnb_proba(self, features: dict[str, float]) -> float:
        X = np.array([[features[n] for n in self.feature_names]])
        return float(self.dnb_model.predict_proba(X)[0][1])

    def predict_result_proba_batch(self, examples: list[Example]) -> np.ndarray:
        X = np.array([[ex.features[n] for n in self.feature_names] for ex in examples])
        return self.result_model.predict_proba(X)

    # -----------------------------------------------------------------------
    # Betting probabilities: model blended with the market
    # -----------------------------------------------------------------------
    # Raw model-vs-odds "edges" were mostly calibration error (e.g. draws in
    # games with a heavy favourite: ~22% predicted, ~12% observed), and out of
    # sample the model is not sharper than the bookmaker average. Value bets
    # therefore use a geometric pool of model and margin-free market, with the
    # model's weight fit on predictions for matches the model did NOT train on
    # (see train.py). Edges shrink by exactly as much as the data says the
    # model deserves.
    def predict_dc_result_proba_batch(self, examples: list[Example]) -> np.ndarray:
        """[A, D, H] probabilities implied by the goal models' score grid."""
        X = np.array([[ex.features[n] for n in self.feature_names] for ex in examples])
        lam_h = np.maximum(0.1, self.home_goal_model.predict(X))
        lam_a = np.maximum(0.1, self.away_goal_model.predict(X))
        out = []
        for lh, la in zip(lam_h, lam_a):
            pmf = _dc_joint_pmf(lh, la, self.rho)
            pmf = pmf / pmf.sum()
            out.append([np.triu(pmf, 1).sum(), np.trace(pmf), np.tril(pmf, -1).sum()])
        return np.array(out)

    @staticmethod
    def market_proba_batch(examples: list[Example]) -> np.ndarray:
        """Margin-free bookmaker [A, D, H] from the pre-match (opening) odds."""
        return np.array([[ex.features["imp_prob_a"], ex.features["imp_prob_d"], ex.features["imp_prob_h"]] for ex in examples])

    @staticmethod
    def log_pool(p_model, p_mkt, w: float) -> np.ndarray:
        """Geometric blend p ~ p_model^w * p_mkt^(1-w), renormalised."""
        lp = w * np.log(np.clip(p_model, 1e-6, 1.0)) + (1 - w) * np.log(np.clip(p_mkt, 1e-6, 1.0))
        p = np.exp(lp - lp.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    def fit_bet_blender(self, p_model, p_mkt, y):
        """Pick the model weight w in [0, 1] that minimises out-of-sample log
        loss. One parameter, so it cannot overfit the way a full multinomial
        recalibrator on ~1.7k matches did (that version scored worse than the
        raw model out of sample)."""
        self.bet_pool_w = self._fit_pool_weight(p_model, p_mkt, y)
        return self.bet_pool_w

    @classmethod
    def _fit_pool_weight(cls, p_model, p_mkt, y) -> float:
        grid = np.linspace(0.0, 1.0, 101)
        losses = [-np.mean(np.log(cls.log_pool(p_model, p_mkt, w)[np.arange(len(y)), y])) for w in grid]
        return float(grid[int(np.argmin(losses))])

    # --- Over/under 2.5 goals: same idea as the 1X2 blend -------------------
    def predict_o25_batch(self, examples: list[Example]) -> np.ndarray:
        """Model P(over 2.5 goals): sub-model + Dixon-Coles grid, through the
        fitted market blender (identical to predict_market_proba("o25"))."""
        X = np.array([[ex.features[n] for n in self.feature_names] for ex in examples])
        class_prob = self.sub_models["o25"].predict_proba(X)[:, 1]
        lam_h = np.maximum(0.1, self.home_goal_model.predict(X))
        lam_a = np.maximum(0.1, self.away_goal_model.predict(X))
        pois = np.array([_market_prob_from_pmf(_dc_joint_pmf(lh, la, self.rho), "o25") for lh, la in zip(lam_h, lam_a)])
        return self.market_blenders["o25"].predict_proba(np.column_stack([class_prob, pois]))[:, 1]

    @staticmethod
    def o25_market_batch(examples: list[Example]) -> np.ndarray:
        """Margin-free bookmaker P(over 2.5); NaN where the match has no goal-line odds."""
        out = []
        for ex in examples:
            o, u = ex.match.over25_odds, ex.match.under25_odds
            out.append((1 / o) / (1 / o + 1 / u) if o and u else np.nan)
        return np.array(out)

    @staticmethod
    def _binary(p: np.ndarray) -> np.ndarray:
        return np.column_stack([1 - p, p])

    def fit_ou_blender(self, p_model, p_mkt, y_over) -> float:
        """Model weight for the over/under 2.5 log pool, fit out of sample."""
        ok = ~np.isnan(p_mkt)
        self.ou_pool_w = self._fit_pool_weight(self._binary(p_model[ok]), self._binary(p_mkt[ok]), np.asarray(y_over)[ok])
        return self.ou_pool_w

    def predict_ou_bet_batch(self, examples: list[Example]) -> np.ndarray | None:
        """Blended P(over 2.5); NaN without goal-line odds, None if no blender was fit."""
        w = getattr(self, "ou_pool_w", None)
        if w is None:
            return None
        p_mkt = self.o25_market_batch(examples)
        p = self.log_pool(self._binary(self.predict_o25_batch(examples)), self._binary(np.nan_to_num(p_mkt, nan=0.5)), w)[:, 1]
        return np.where(np.isnan(p_mkt), np.nan, p)

    def predict_bet_proba_batch(self, examples: list[Example]) -> np.ndarray | None:
        """Blended [A, D, H] for value-bet decisions; None if no blender was fit."""
        w = getattr(self, "bet_pool_w", None)
        if w is None:
            return None
        return self.log_pool(self.predict_result_proba_batch(examples), self.market_proba_batch(examples), w)

    def save(self, path: str):
        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str) -> "FootballModel":
        with open(path, "rb") as f:
            return pickle.load(f)

