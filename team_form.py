"""Rolling team form: an exponentially weighted share of each round's points.

A team's form for round r only uses rounds before r, so a race never sees
its own result. Teams with no prior rounds (round 1) get 0.
"""
import pandas as pd

HALFLIFE = 3  # rounds


def round_shares(results):
    """results: one row per driver-race with columns round, constructor, points.

    Returns a constructor x round table of each team's share of the points
    scored in that round.
    """
    team = (results.groupby(['constructor', 'round'])['points'].sum()
            .unstack('round', fill_value=0).sort_index(axis=1))
    return team / team.sum()


def add_team_form(df, results, halflife=HALFLIFE):
    """Add a team_form column to df (columns round, constructor).

    Shares come from the full results table, so rounds or drivers dropped
    from df still count towards form.
    """
    share = round_shares(results)
    form = share.T.ewm(halflife=halflife).mean().T.shift(1, axis=1)  # prior rounds only
    form = form.stack().rename('team_form').reset_index()
    out = df.merge(form, on=['constructor', 'round'], how='left')
    out['team_form'] = out['team_form'].fillna(0)
    return out


def current_form(results, halflife=HALFLIFE):
    """Form going into the next round: EWM over every completed round.

    Returns a Series indexed by constructor.
    """
    share = round_shares(results)
    return share.T.ewm(halflife=halflife).mean().iloc[-1]


def results_frame(races):
    """Flatten jolpica.fetch_races(season, 'results') into one row per driver-race."""
    rows = []
    for rnd, race in races.items():
        for r in race['Results']:
            rows.append({
                'round': rnd,
                'driver_id': r['Driver']['driverId'],
                'driver': r['Driver'].get('code', r['Driver']['driverId']),
                'constructor': r['Constructor']['constructorId'],
                'constructor_name': r['Constructor']['name'],
                'position': int(r['position']),
                'points': float(r.get('points', 0)),
            })
    return pd.DataFrame(rows)
