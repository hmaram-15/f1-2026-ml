"""Tire model: predicted lap-time gap to the race's fastest lap (fuel-corrected).

Loads every completed 2026 race from FastF1, removes the fuel-burn effect
from lap times, and fits a gradient-boosting model of the lap-time delta.
The model is constrained to be non-decreasing in tyre age, so an older tyre
is never predicted to be faster than a newer one, all else equal.

Usage:
    python3 tire_analysis.py            # full run: train, check, export
    python3 tire_analysis.py --coefs    # only print per-race fuel coefficients
"""
import json
import sys

import fastf1
import joblib
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

fastf1.Cache.enable_cache('cache')

FEATURES = ['TyreLife', 'CompoundNum', 'RaceNum', 'Stint']
COMPOUND_MAP = {'SOFT': 0, 'MEDIUM': 1, 'HARD': 2, 'INTERMEDIATE': 3, 'WET': 4}


def load_laps(year=2026):
    """Load race laps for every completed event, finishers only."""
    schedule = fastf1.get_event_schedule(year, include_testing=False)
    completed = schedule[schedule['EventDate'] < pd.Timestamp.now()]
    print('Completed events:', completed['EventName'].tolist())

    all_laps = []
    for race in completed['EventName']:
        print(f'Loading {race} {year}...')
        try:
            s = fastf1.get_session(year, race, 'R')
            s.load(telemetry=False, weather=False, messages=False)
            if s.laps is None or len(s.laps) == 0:
                print(f'Skipping {race}: no lap data')
                continue
            laps = s.laps.copy()
            winner_laps = s.results['Laps'].max()
            finishers = s.results[
                (s.results['Laps'] >= winner_laps - 1) &
                (s.results['Status'] != 'Retired')
            ]['DriverNumber'].values
            laps = laps[laps['DriverNumber'].isin(finishers)].copy()
            laps['Race'] = race
            laps['Year'] = year
            all_laps.append(laps)
        except Exception as e:
            print(f'Skipping {race}: {e}')

    combined = pd.concat(all_laps, ignore_index=True)
    print(f"Races loaded: {combined['Race'].nunique()}")
    return combined


def clean_laps(combined):
    """Green-flag laps, no out-laps, outliers and thin groups removed."""
    combined = combined[combined['TrackStatus'] == '1']
    combined = combined[combined['TyreLife'] > 1].copy()
    combined['LapTimeSeconds'] = combined['LapTime'].dt.total_seconds()
    combined = combined.dropna(subset=['LapTimeSeconds', 'LapNumber', 'TyreLife', 'Compound'])

    # Outliers per race and compound
    keep = []
    for _, group in combined.groupby(['Race', 'Compound']):
        mean, std = group['LapTimeSeconds'].mean(), group['LapTimeSeconds'].std()
        keep.append(group[abs(group['LapTimeSeconds'] - mean) < 2 * std])
    combined = pd.concat(keep)

    # Drop (Race, Compound, TyreLife) groups with fewer than 3 laps
    rows_before = len(combined)
    counts = combined.groupby(['Race', 'Compound', 'TyreLife'])['TyreLife'].transform('count')
    combined = combined[counts >= 3].copy()
    print(f'Min-sample filter: {rows_before} -> {len(combined)} rows')

    # Stint number per driver
    combined['Stint'] = combined.groupby(['Race', 'Driver'])['TyreLife'].transform(
        lambda x: (x.diff() < 0).cumsum() + 1
    )
    return combined


def fuel_coef(df):
    """Seconds per lap gained from fuel burn, holding driver, compound and tyre age fixed."""
    m = smf.ols('LapTimeSeconds ~ C(Driver) + C(Compound) + LapNumber + TyreLife', df).fit()
    return m.params['LapNumber']


def fuel_coefficients(combined):
    return combined.groupby('Race').apply(fuel_coef, include_groups=False)


def build_dataset(combined, coefs):
    """Fuel-correct lap times, then express each lap as a delta to the race's fastest."""
    combined = combined.copy()
    combined['LapTimeFuelCorr'] = (combined['LapTimeSeconds']
                                   - combined['Race'].map(coefs) * combined['LapNumber'])
    combined['FastestLap'] = combined.groupby('Race')['LapTimeFuelCorr'].transform('min')
    combined['LapTimeDelta'] = combined['LapTimeFuelCorr'] - combined['FastestLap']

    combined['CompoundNum'] = combined['Compound'].map(COMPOUND_MAP)
    race_map = {race: i for i, race in enumerate(combined['Race'].unique())}
    combined['RaceNum'] = combined['Race'].map(race_map)
    return combined, race_map


def fit(X, y):
    """Delta model: non-decreasing in TyreLife; race and compound are categorical."""
    model = HistGradientBoostingRegressor(
        monotonic_cst=[1, 0, 0, 0],                       # FEATURES order
        categorical_features=[False, True, True, False],
        max_iter=300, learning_rate=0.05, random_state=0,
    )
    return model.fit(X, y)


def grouped_split(combined, random_state=42):
    """Train/test indices with whole races held out."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
    return next(gss.split(combined, groups=combined['Race']))


def holdout_mae(combined):
    """MAE on races the model never saw during training."""
    X = combined[FEATURES].values
    y = combined['LapTimeDelta'].values
    tr, te = grouped_split(combined)
    model = fit(X[tr], y[tr])
    mae = mean_absolute_error(y[te], model.predict(X[te]))
    test_races = sorted(combined.iloc[te]['Race'].unique())
    return mae, test_races


def max_tyre_life(combined):
    """{race: {compound: 95th percentile of TyreLife}} from the training laps."""
    q = combined.groupby(['Race', 'Compound'])['TyreLife'].quantile(0.95).astype(int)
    out = {}
    for (race, compound), life in q.items():
        out.setdefault(race, {})[compound] = int(life)
    return out


def _curve(model, race_num, comp_num, top, stint=1):
    lives = np.arange(2, top + 1)
    X = np.column_stack([lives, np.full_like(lives, comp_num),
                         np.full_like(lives, race_num), np.full_like(lives, stint)])
    return lives, model.predict(X)


def _pairs(race_map, valid_combinations, max_life):
    """(race, compound, race_num, comp_num, limit) for every valid pair."""
    inv_race = {v: k for k, v in race_map.items()}
    inv_comp = {v: k for k, v in COMPOUND_MAP.items()}
    for race_num, comp_num in sorted(valid_combinations):
        race, compound = inv_race[race_num], inv_comp[comp_num]
        yield race, compound, race_num, comp_num, max_life.get(race, {}).get(compound, 0)


def monotonicity_failures(model, race_map, valid_combinations, max_life, stints=(1, 2, 3)):
    """(race, compound, stint) where predicted delta drops as tyre_life rises."""
    failures = []
    for race, compound, race_num, comp_num, top in _pairs(race_map, valid_combinations, max_life):
        if top < 3:
            continue
        for stint in stints:
            lives, pred = _curve(model, race_num, comp_num, top, stint)
            drops = np.diff(pred)
            if (drops < -1e-9).any():
                worst = int(np.argmin(drops))
                failures.append((race, compound, stint,
                                 int(lives[worst]), float(drops[worst])))
    return failures


def slope_report(model, race_map, valid_combinations, max_life, low=0.1, high=4.0):
    """Stint-1 rise from TyreLife 2 to each pair's limit; flags implausibly flat or steep curves."""
    rows = []
    for race, compound, race_num, comp_num, top in _pairs(race_map, valid_combinations, max_life):
        if top < 3:
            continue
        _, pred = _curve(model, race_num, comp_num, top)
        rise = float(pred[-1] - pred[0])
        flag = f'LOW <{low}s' if rise < low else f'HIGH >{high}s' if rise > high else ''
        rows.append({'race': race, 'compound': compound, 'limit': top,
                     'start_s': round(float(pred[0]), 3), 'end_s': round(float(pred[-1]), 3),
                     'rise_s': round(rise, 3), 'flag': flag})
    return rows


def main():
    combined = clean_laps(load_laps())
    coefs = fuel_coefficients(combined)
    print('\nFuel coefficient per race (s/lap):')
    print(coefs.round(4).to_string())

    if '--coefs' in sys.argv:
        return
    if (coefs >= 0).any():
        sys.exit('Non-negative fuel coefficient found; not exporting. Investigate first.')

    combined, race_map = build_dataset(combined, coefs)
    print(f"\nRaces: {combined['Race'].nunique()}  Clean laps: {len(combined)}")

    mae, test_races = holdout_mae(combined)
    print(f'Race-grouped holdout MAE: {mae:.3f}s (test races: {test_races})')

    valid_combinations = set(zip(combined['RaceNum'].astype(int),
                                 combined['CompoundNum'].astype(int)))
    max_life = max_tyre_life(combined)
    print('Max tyre life per (race, compound), 95th pct:')
    for race, comps in max_life.items():
        print(f'  {race}: {comps}')

    # Production model: fit on every race so the API can serve all of them.
    model = fit(combined[FEATURES].values, combined['LapTimeDelta'].values)

    failures = monotonicity_failures(model, race_map, valid_combinations, max_life)
    if failures:
        print(f'\nMonotonicity check FAILED for {len(failures)} (race, compound, stint):')
        for f in failures:
            print(f'  {f[0]} {f[1]} stint {f[2]}: drops {f[4]:.3f}s after lap {f[3]}')
        sys.exit('Not exporting a model whose delta falls with tyre age.')
    print('\nMonotonicity check passed for all valid (race, compound) pairs, stints 1-3.')

    slopes = slope_report(model, race_map, valid_combinations, max_life)
    print('\nSlope check (stint 1, rise from lap 2 to the pair limit):')
    for r in slopes:
        print(f"  {r['race']:24s} {r['compound']:6s} limit {r['limit']:2d}  "
              f"{r['start_s']:6.3f} -> {r['end_s']:6.3f}  rise {r['rise_s']:6.3f}s  {r['flag']}")
    print(f"Flagged: {sum(1 for r in slopes if r['flag'])} of {len(slopes)}")

    joblib.dump(model, 'tire_model.pkl')
    joblib.dump(race_map, 'race_map.pkl')
    joblib.dump(COMPOUND_MAP, 'compound_map.pkl')
    joblib.dump(valid_combinations, 'valid_combinations.pkl')
    with open('max_tyre_life.json', 'w') as f:
        json.dump(max_life, f, indent=2)
    print('Saved tire_model.pkl, race_map.pkl, compound_map.pkl, '
          'valid_combinations.pkl, max_tyre_life.json')


if __name__ == '__main__':
    main()
