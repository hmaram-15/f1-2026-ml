"""Holdout metrics for both models. Writes metrics.json and metrics.txt.

Podium model: chronological holdout (train on early rounds, test on the
last race_model.N_TEST_ROUNDS), compared against two baselines. About 14%
of drivers finish on the podium, so accuracy only means something next to
the "always no podium" baseline.

Tire model: MAE on whole races held out (GroupShuffleSplit), compared
against predicting the training mean.

Run race_model.py first: it writes the podium dataset this script reads.
Tire data comes from the local FastF1 cache.
"""
import json
import logging
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             mean_absolute_error, precision_score, recall_score)

import race_model as rm
import tire_analysis as ta


def classification(y, y_pred, score):
    return {
        'accuracy': accuracy_score(y, y_pred),
        'precision': precision_score(y, y_pred, zero_division=0),
        'recall': recall_score(y, y_pred, zero_division=0),
        'f1': f1_score(y, y_pred, zero_division=0),
        'pr_auc': average_precision_score(y, score),
    }


def podium_metrics():
    if not os.path.exists(rm.DATA_PATH):
        sys.exit(f'{rm.DATA_PATH} not found: run race_model.py first.')
    df = pd.read_csv(rm.DATA_PATH)
    train, test = rm.chronological_split(df)
    model = rm.train(train)

    y = test['podium'].values
    proba = model.predict_proba(test[rm.FEATURES].values)[:, 1]
    grid = test['grid'].values
    return {
        'train_rounds': [int(train['round'].min()), int(train['round'].max())],
        'test_rounds': [int(test['round'].min()), int(test['round'].max())],
        'train_rows': len(train),
        'test_rows': len(test),
        'test_podium_rate': float(y.mean()),
        'model': classification(y, (proba >= 0.5).astype(int), proba),
        # PR-AUC of a constant score equals the podium rate.
        'baseline_always_no_podium': classification(y, np.zeros_like(y), np.zeros(len(y))),
        # Lower grid = more likely, so score with -grid.
        'baseline_grid_top3': classification(y, (grid <= 3).astype(int), -grid),
    }


def tire_metrics():
    import fastf1
    fastf1.set_log_level('ERROR')
    logging.getLogger('fastf1').setLevel(logging.ERROR)

    combined = ta.clean_laps(ta.load_laps())
    coefs = ta.fuel_coefficients(combined)
    combined, _ = ta.build_dataset(combined, coefs)

    X = combined[ta.FEATURES].values
    y = combined['LapTimeDelta'].values
    tr, te = ta.grouped_split(combined)
    model = ta.fit(X[tr], y[tr])
    return {
        'races': int(combined['Race'].nunique()),
        'race_names': sorted(combined['Race'].unique()),
        'clean_laps': len(combined),
        'test_races': sorted(combined.iloc[te]['Race'].unique()),
        'mae_s': mean_absolute_error(y[te], model.predict(X[te])),
        'baseline_train_mean_mae_s': mean_absolute_error(y[te], np.full(len(te), y[tr].mean())),
        'fuel_coef_s_per_lap': {k: round(float(v), 4) for k, v in coefs.items()},
    }


def report(m):
    p, t = m['podium'], m['tire']
    lines = [
        'PODIUM MODEL  (chronological holdout)',
        f"  train rounds {p['train_rounds'][0]}-{p['train_rounds'][1]} ({p['train_rows']} rows), "
        f"test rounds {p['test_rounds'][0]}-{p['test_rounds'][1]} ({p['test_rows']} rows)",
        f"  podium rate in test set: {p['test_podium_rate']:.1%}",
        f"  {'':28s}{'accuracy':>9s}{'precision':>10s}{'recall':>8s}{'F1':>7s}{'PR-AUC':>8s}",
    ]
    for key, label in [('model', 'XGBoost [grid,gap,form,champ]'),
                       ('baseline_always_no_podium', 'baseline: always no podium'),
                       ('baseline_grid_top3', 'baseline: podium if grid<=3')]:
        r = p[key]
        lines.append(f"  {label:28s}{r['accuracy']:9.3f}{r['precision']:10.3f}{r['recall']:8.3f}"
                     f"{r['f1']:7.3f}{r['pr_auc']:8.3f}")
    lines += [
        '',
        'TIRE MODEL  (race-grouped holdout)',
        f"  races: {t['races']}, clean laps: {t['clean_laps']}",
        f"  test races: {', '.join(t['test_races'])}",
        f"  MAE: {t['mae_s']:.3f} s   (baseline, predict training mean: {t['baseline_train_mean_mae_s']:.3f} s)",
    ]
    return '\n'.join(lines)


def main():
    metrics = {'podium': podium_metrics(), 'tire': tire_metrics()}
    text = report(metrics)
    print('\n' + text)
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2, default=float)
    with open('metrics.txt', 'w') as f:
        f.write(text + '\n')
    print('\nSaved metrics.json and metrics.txt')


if __name__ == '__main__':
    main()
