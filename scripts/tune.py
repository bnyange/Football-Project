import optuna
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import LabelEncoder
from football_predictor.data import (
    FEATURE_NAMES, build_examples, load_all_competitions_calendar,
    load_dataset, load_fbref_matches, load_injury_impact, load_player_impact_deltas,
)
from train import load_historical_matches, load_xg_map

def objective(trial):
    # 1. XGBoost Hyperparameters
    xgb_params = {
        "n_estimators": trial.suggest_int("xgb_n_estimators", 400, 1200, step=100),
        "max_depth": trial.suggest_int("xgb_max_depth", 3, 8),
        "learning_rate": trial.suggest_float("xgb_learning_rate", 0.001, 0.02, log=True),
        "min_child_weight": trial.suggest_int("xgb_min_child_weight", 5, 20),
        "gamma": trial.suggest_float("xgb_gamma", 0.0, 1.0),
        "reg_alpha": trial.suggest_float("xgb_reg_alpha", 0.1, 5.0),
        "reg_lambda": trial.suggest_float("xgb_reg_lambda", 5.0, 30.0),
        "subsample": trial.suggest_float("xgb_subsample", 0.5, 0.9),
        "colsample_bytree": trial.suggest_float("xgb_colsample_bytree", 0.5, 0.9),
        "random_state": 42,
        "tree_method": "hist",
        "verbosity": 0,
    }
    
    # 2. Random Forest Hyperparameters
    rf_params = {
        "n_estimators": trial.suggest_int("rf_n_estimators", 200, 600, step=100),
        "max_depth": trial.suggest_int("rf_max_depth", 5, 12),
        "min_samples_leaf": trial.suggest_int("rf_min_samples_leaf", 5, 30),
        "random_state": 42,
    }

    # 3. Meta-Learner (Logistic Regression) Hyperparameters
    lr_c = trial.suggest_float("lr_c", 0.1, 2.0, log=True)

    # Cross-validation
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    losses = []
    
    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        w_train = weights[train_idx]
        
        xgb = XGBClassifier(**xgb_params)
        rf = RandomForestClassifier(**rf_params)
        lr = LogisticRegression(C=0.005, max_iter=1000) # Keep base LR stable
        
        stack = CalibratedClassifierCV(
            StackingClassifier(
                estimators=[('xgb', xgb), ('rf', rf), ('lr', lr)],
                final_estimator=LogisticRegression(C=lr_c, penalty="l2", max_iter=1000),
                cv=3,
                n_jobs=-1
            ),
            method="isotonic",
            cv=3,
        )
        
        stack.fit(X_train, y_train, sample_weight=w_train)
        probs = stack.predict_proba(X_val)
        losses.append(log_loss(y_val, probs))
        
    return np.mean(losses)

if __name__ == "__main__":
    print("📂 Loading data for tuning...")
    all_matches = load_historical_matches()
    xg_map = load_xg_map()
    inj_map = load_injury_impact()
    impact_map = load_player_impact_deltas()
    all_comp_calendar = load_all_competitions_calendar()
    
    examples, _ = build_examples(all_matches, xg_data=xg_map, injury_data=inj_map, impact_data=impact_map, all_comp_calendar=all_comp_calendar)
    
    X = np.array([[ex.features[n] for n in FEATURE_NAMES] for ex in examples])
    le = LabelEncoder()
    y = le.fit_transform([ex.result_target for ex in examples])
    weights = np.array([ex.weight for ex in examples])
    
    print(f"🚀 Starting Optuna Study (50 trials)...")
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=50)
    
    print("\n✨ Best Trial:")
    print(f"  Value (Log Loss): {study.best_trial.value:.4f}")
    print("  Params:")
    for key, value in study.best_trial.params.items():
        print(f"    {key}: {value}")
