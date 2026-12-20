"""Podium model: XGBoost on [grid, gap, team_form, champ].

Every feature uses only information available before the race:
- grid, gap: qualifying for that round
- team_form: EWM of the team's share of points in earlier rounds
- champ: championship position after the previous completed round

Rounds without prior standings (round 1) are skipped.
Validation is chronological: the last N_TEST_ROUNDS rounds are held out.
"""
import os
import time

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

import jolpica
from team_form import add_team_form, results_frame

SEASON = 2026
FEATURES = ['grid', 'gap', 'team_form', 'champ']
N_TEST_ROUNDS = 5
WEIGHT_HALFLIFE = 6  # rounds
DATA_PATH = os.path.join('cache', f'race_data_{SEASON}.csv')


def time_to_seconds(time_str):
    if not time_str or ':' not in time_str:
        return None
    minutes, seconds = time_str.split(':')
    return int(minutes) * 60 + float(seconds)


def qualifying_frame(races):
    rows = []
    for rnd, race in races.items():
        for q in race['QualifyingResults']:
            times = [time_to_seconds(q.get(k)) for k in ('Q1', 'Q2', 'Q3')]
            times = [t for t in times if t is not None]
            rows.append({
                'round': rnd,
                'driver_id': q['Driver']['driverId'],
                'grid': int(q['position']),
                'best_quali': min(times) if times else np.nan,
            })
    df = pd.DataFrame(rows)
    df['gap'] = df['best_quali'] - df.groupby('round')['best_quali'].transform('min')
    return df


def standings_frame(season, rounds):
    """Championship position going into each round (after the previous completed round)."""
    rows = []
    for prev, rnd in zip(rounds, rounds[1:]):
        time.sleep(0.5)  # stay under Jolpica's burst limit
        data = jolpica.get_json(f"{season}/{prev}/driverStandings.json")
        lists = data['MRData']['StandingsTable']['StandingsLists']
        for s in (lists[0]['DriverStandings'] if lists else []):
            if 'position' in s:
                rows.append({'round': rnd, 'driver_id': s['Driver']['driverId'],
                             'champ': int(s['position'])})
    return pd.DataFrame(rows)


def build_dataset(season=SEASON):
    results = results_frame(jolpica.fetch_races(season, 'results'))
    quali = qualifying_frame(jolpica.fetch_races(season, 'qualifying'))
    rounds = sorted(results['round'].unique())
    standings = standings_frame(season, rounds)

    df = (results.merge(quali, on=['round', 'driver_id'])
                 .merge(standings, on=['round', 'driver_id']))
    df = add_team_form(df, results)

    missing_gap = df['gap'].isna().sum()
    if missing_gap:
        print(f'Dropping {missing_gap} rows with no qualifying time')
        df = df.dropna(subset=['gap'])

    df['podium'] = (df['position'] <= 3).astype(int)
    return df.sort_values(['round', 'grid']).reset_index(drop=True)


def chronological_split(df, n_test=N_TEST_ROUNDS):
    test_rounds = sorted(df['round'].unique())[-n_test:]
    test = df['round'].isin(test_rounds)
    return df[~test], df[test]


def recency_weights(rounds, halflife=WEIGHT_HALFLIFE):
    return 0.5 ** ((rounds.max() - rounds) / halflife)


def train(df, halflife=WEIGHT_HALFLIFE):
    model = XGBClassifier(n_estimators=100, max_depth=3, random_state=42)
    model.fit(df[FEATURES].values, df['podium'].values,
              sample_weight=recency_weights(df['round'], halflife).values)
    return model


def main():
    df = build_dataset()
    os.makedirs('cache', exist_ok=True)
    df.to_csv(DATA_PATH, index=False)

    rounds = sorted(df['round'].unique())
    print(f'Rounds with features: {rounds[0]}-{rounds[-1]} ({len(rounds)} rounds), rows: {len(df)}')
    print(f"Podium rate: {df['podium'].mean():.3f}")

    # Production model: all rounds, weighted towards the most recent.
    model = train(df)
    joblib.dump(model, 'race_model.pkl')
    print(f'Saved race_model.pkl and {DATA_PATH}. Run evaluate.py for holdout metrics.')


if __name__ == '__main__':
    main()
