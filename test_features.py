"""Tests for the training-side code: team form, chronological split,
recency weights and the Jolpica client. No network access is needed.
"""
import os
import unittest
from unittest import mock

import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
import jolpica  # noqa: E402
import race_model  # noqa: E402
from team_form import add_team_form, current_form, round_shares  # noqa: E402


def _results():
    # Mercedes dominates round 1, Ferrari round 2, McLaren round 3.
    return pd.DataFrame([
        (1, 'mercedes', 25), (1, 'mercedes', 18), (1, 'ferrari', 15), (1, 'mclaren', 0),
        (2, 'ferrari', 25), (2, 'ferrari', 18), (2, 'mercedes', 15), (2, 'mclaren', 0),
        (3, 'mclaren', 25), (3, 'mclaren', 18), (3, 'ferrari', 15), (3, 'mercedes', 0),
    ], columns=['round', 'constructor', 'points'])


def _rows(results):
    return results.drop_duplicates(['round', 'constructor'])[['round', 'constructor']]


class TeamFormTests(unittest.TestCase):

    def test_shares_sum_to_one_per_round(self):
        np.testing.assert_allclose(round_shares(_results()).sum().values, 1.0)

    def test_round_one_is_zero(self):
        out = add_team_form(_rows(_results()), _results())
        self.assertTrue((out.loc[out['round'] == 1, 'team_form'] == 0).all())

    def test_round_two_equals_round_one_share(self):
        out = add_team_form(_rows(_results()), _results()).set_index(['round', 'constructor'])
        self.assertAlmostEqual(out.loc[(2, 'mercedes'), 'team_form'], 43 / 58)
        self.assertAlmostEqual(out.loc[(2, 'ferrari'), 'team_form'], 15 / 58)

    def test_no_leakage_from_the_round_itself(self):
        # Changing round 3's result must not change anyone's round-3 form.
        before = add_team_form(_rows(_results()), _results())
        flipped = _results()
        flipped.loc[flipped['round'] == 3, 'points'] = [0, 0, 0, 100]
        after = add_team_form(_rows(flipped), flipped)
        r3 = lambda df: df[df['round'] == 3].set_index('constructor')['team_form']
        pd.testing.assert_series_equal(r3(before), r3(after))

    def test_rows_missing_from_df_still_count(self):
        # Shares come from the full results, not just the feature rows.
        rows = _rows(_results())
        out = add_team_form(rows[rows['round'] != 1], _results()).set_index(['round', 'constructor'])
        self.assertAlmostEqual(out.loc[(2, 'mercedes'), 'team_form'], 43 / 58)

    def test_team_absent_in_a_round_counts_as_zero(self):
        full = add_team_form(_rows(_results()), _results()).set_index(['round', 'constructor'])
        results = _results()
        results = results[~((results['round'] == 2) & (results['constructor'] == 'mercedes'))]
        absent = add_team_form(_rows(results), results).set_index(['round', 'constructor'])
        # Missing round 2 counts as a 0 share, so round-3 form drops.
        self.assertLess(absent.loc[(3, 'mercedes'), 'team_form'], full.loc[(3, 'mercedes'), 'team_form'])
        self.assertGreater(absent.loc[(3, 'mercedes'), 'team_form'], 0)

    def test_current_form_includes_latest_round(self):
        form = current_form(_results())
        before_r3 = add_team_form(_rows(_results()), _results()).set_index(['round', 'constructor'])
        # McLaren won round 3: its form going into round 4 must rise above its round-3 form.
        self.assertGreater(form['mclaren'], before_r3.loc[(3, 'mclaren'), 'team_form'])
        shares = round_shares(_results())
        expected = shares.T.ewm(halflife=3).mean().iloc[-1]
        pd.testing.assert_series_equal(form, expected)


class ChronologyTests(unittest.TestCase):

    def frame(self):
        return pd.DataFrame({'round': np.repeat(np.arange(2, 13), 3), 'podium': 0})

    def test_split_holds_out_last_five_rounds(self):
        train, test = race_model.chronological_split(self.frame())
        self.assertEqual(sorted(test['round'].unique()), [8, 9, 10, 11, 12])
        self.assertLess(train['round'].max(), test['round'].min())

    def test_recency_weights(self):
        w = race_model.recency_weights(pd.Series([12, 6, 0]), halflife=6)
        np.testing.assert_allclose(w.values, [1.0, 0.5, 0.25])


class JolpicaClientTests(unittest.TestCase):

    def resp(self, status=200, payload=None, headers=None):
        r = mock.Mock(status_code=status, headers=headers or {})
        r.json.return_value = payload
        return r

    def test_retries_after_429(self):
        ok = self.resp(payload={'ok': 1})
        with mock.patch.object(jolpica.requests, 'get',
                               side_effect=[self.resp(429, headers={'Retry-After': '1'}), ok]) as get, \
             mock.patch.object(jolpica.time, 'sleep') as sleep:
            self.assertEqual(jolpica.get_json('x'), {'ok': 1})
        self.assertEqual(get.call_count, 2)
        sleep.assert_called_once_with(1.0)

    def test_merges_race_split_across_pages(self):
        def page(results, total):
            return {'MRData': {'total': str(total), 'RaceTable': {'Races': [
                {'round': '1', 'Results': results}]}}}
        first = [{'position': str(i)} for i in range(1, 101)]
        second = [{'position': str(i)} for i in range(101, 111)]
        with mock.patch.object(jolpica, 'get_json', side_effect=[page(first, 110), page(second, 110)]):
            races = jolpica.fetch_races(2026, 'results')
        self.assertEqual(len(races[1]['Results']), 110)


if __name__ == '__main__':
    unittest.main()
