"""Tests for the Flask API in app.py.

Covers:
- fetch_race_context(): full standings and results as readable lines, and
  the "Final standings" heading once the season is complete.
- get_completed_rounds_for_chat(): request timeouts, TTL cache, bounded
  pagination.
- /predict: team_form computed server-side from Jolpica, constructor
  lookup, 400 for unknown constructors and bad params, 503 when Jolpica fails.
- /predict_tire: valid prediction, unknown compound/race, tyre_life over
  the limit, missing or malformed params. Uses the exported .pkl files.
- /chat: system prompt rules.

All Jolpica and Gemini calls are faked; no network access is needed.
Run inside ML/:  python3 -m unittest discover -v
"""
import os
import unittest
from unittest import mock

import numpy as np

# app.py loads its .pkl files with relative paths at import time.
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import app  # noqa: E402
import jolpica  # noqa: E402


# ---------------------------------------------------------------- fakes

def _driver(i):
    return {'driverId': f'd{i}', 'code': f'D{i:02d}', 'familyName': f'Driver{i}'}


def _standings_payload(n=22):
    return {'MRData': {'StandingsTable': {'StandingsLists': [{
        'DriverStandings': [
            {'position': str(i), 'points': str(400 - i * 10), 'wins': str(max(0, 5 - i)),
             'Driver': _driver(i)}
            for i in range(1, n + 1)
        ]
    }]}}}


def _results_payload(n=22):
    return {'MRData': {'RaceTable': {'Races': [{
        'Results': [
            {'position': str(i), 'points': str(max(0, 26 - i * 2)), 'Driver': _driver(i)}
            for i in range(1, n + 1)
        ]
    }]}}}


def _schedule_payload(total):
    return {'MRData': {'total': str(total), 'RaceTable': {'Races': []}}}


def _response(payload, status=200):
    resp = mock.Mock(status_code=status, headers={})
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def _router(routes):
    """requests.get replacement: first route whose key is in the URL wins."""
    def get(url, timeout=None):
        for key, payload in routes.items():
            if key in url:
                return _response(payload)
        raise AssertionError(f'unexpected URL {url}')
    return get


def _season_results_page(rounds, total=None):
    """A results.json page. rounds: {round: [(constructorId, name, points), ...]}"""
    races = []
    count = 0
    for rnd, entries in rounds.items():
        results = []
        for pos, (cid, name, pts) in enumerate(entries, start=1):
            results.append({'position': str(pos), 'points': str(pts), 'Driver': _driver(count),
                            'Constructor': {'constructorId': cid, 'name': name}})
            count += 1
        races.append({'round': str(rnd), 'Results': results})
    return {'MRData': {'total': str(count if total is None else total),
                       'RaceTable': {'Races': races}}}


class CacheResetMixin:
    def setUp(self):
        app._cache.clear()
        self.addCleanup(app._cache.clear)


# ------------------------------------------------------- race context

class FetchRaceContextTests(CacheResetMixin, unittest.TestCase):

    def run_with(self, rounds, standings, results, scheduled=23):
        routes = {'driverStandings.json': standings, '/results.json': results,
                  '2026.json': _schedule_payload(scheduled)}
        with mock.patch.object(app, 'get_completed_rounds_for_chat', return_value=rounds), \
             mock.patch.object(app.requests, 'get', side_effect=_router(routes)) as get:
            return app.fetch_race_context(), get

    def test_uses_latest_round(self):
        ctx, get = self.run_with([1, 2, 9, 4], _standings_payload(), _results_payload())
        urls = [c.args[0] for c in get.call_args_list if 'standings' in c.args[0].lower()
                or 'results' in c.args[0]]
        self.assertTrue(urls and all('/2026/9/' in u for u in urls), urls)
        self.assertIn('Latest Race Results (Round 9)', ctx)

    def test_mid_season_heading(self):
        ctx, _ = self.run_with([9], _standings_payload(), _results_payload(), scheduled=23)
        self.assertIn('Current 2026 F1 Championship (after Round 9)', ctx)
        self.assertNotIn('Final', ctx)

    def test_season_complete_heading(self):
        ctx, _ = self.run_with([22, 23], _standings_payload(), _results_payload(), scheduled=23)
        self.assertIn('Final 2026 F1 Championship standings (season complete, 23 rounds)', ctx)
        self.assertNotIn('after Round', ctx)

    def test_schedule_unavailable_falls_back_to_mid_season(self):
        def get(url, timeout=None):
            if '2026.json' in url:
                raise app.requests.ConnectionError('down')
            return _router({'driverStandings.json': _standings_payload(),
                            '/results.json': _results_payload()})(url, timeout)
        with mock.patch.object(app, 'get_completed_rounds_for_chat', return_value=[23]), \
             mock.patch.object(app.requests, 'get', side_effect=get):
            ctx = app.fetch_race_context()
        self.assertIn('after Round 23', ctx)

    def test_includes_full_standings_capped_at_20(self):
        ctx, _ = self.run_with([3], _standings_payload(22), _results_payload(22))
        block = ctx.split('**Full Driver Standings:**')[1].split('**Latest Race Results')[0]
        lines = [l for l in block.strip().splitlines() if l]
        self.assertEqual(len(lines), 20)
        self.assertIn('7. D07 (Driver7) - 330 pts, 0 wins', ctx)
        self.assertIn('20. D20 (Driver20)', ctx)
        self.assertNotIn('21. D21', ctx)

    def test_includes_all_finishers_capped_at_20(self):
        ctx, _ = self.run_with([3], _standings_payload(), _results_payload(22))
        block = ctx.split('**Latest Race Results (Round 3):**')[1]
        lines = [l for l in block.strip().splitlines() if l]
        self.assertEqual(len(lines), 20)
        self.assertEqual(lines[0], '1. D01 (Driver1) - 24 pts')
        self.assertIn('4. D04 (Driver4) - 18 pts', ctx)

    def test_formats_as_text_not_raw_dicts(self):
        ctx, _ = self.run_with([3], _standings_payload(), _results_payload())
        self.assertNotIn("{'", ctx)
        self.assertNotIn("'Driver'", ctx)

    def test_missing_driver_code_falls_back(self):
        standings = _standings_payload(1)
        del standings['MRData']['StandingsTable']['StandingsLists'][0]['DriverStandings'][0]['Driver']['code']
        ctx, _ = self.run_with([1], standings, _results_payload(1))
        self.assertIn('1. N/A (Driver1)', ctx)

    def test_empty_standings_and_results(self):
        empty_s = {'MRData': {'StandingsTable': {'StandingsLists': []}}}
        empty_r = {'MRData': {'RaceTable': {'Races': []}}}
        ctx, _ = self.run_with([5], empty_s, empty_r)
        self.assertIn('after Round 5', ctx)
        self.assertNotIn('Live data unavailable', ctx)

    def test_no_completed_rounds(self):
        with mock.patch.object(app, 'get_completed_rounds_for_chat', return_value=[]):
            self.assertEqual(app.fetch_race_context(), '(No 2026 race data available yet)')

    def test_network_error_is_reported_not_raised(self):
        with mock.patch.object(app, 'get_completed_rounds_for_chat', side_effect=RuntimeError('boom')):
            self.assertEqual(app.fetch_race_context(), '(Live data unavailable: boom)')


# ----------------------------------------------- completed rounds / cache

class CompletedRoundsTests(CacheResetMixin, unittest.TestCase):

    SEASON = {1: [('mercedes', 'Mercedes', 25)], 2: [('ferrari', 'Ferrari', 25)],
              5: [('mercedes', 'Mercedes', 25)]}

    def test_returns_sorted_rounds_and_passes_timeout(self):
        with mock.patch.object(app.requests, 'get',
                               side_effect=_router({'results.json': _season_results_page(self.SEASON)})) as get:
            self.assertEqual(app.get_completed_rounds_for_chat(), [1, 2, 5])
        for call in get.call_args_list:
            self.assertEqual(call.kwargs.get('timeout'), jolpica.TIMEOUT)

    def test_second_call_is_served_from_cache(self):
        with mock.patch.object(app.requests, 'get',
                               side_effect=_router({'results.json': _season_results_page(self.SEASON)})) as get:
            app.get_completed_rounds_for_chat()
            calls = get.call_count
            app.get_completed_rounds_for_chat()
            self.assertEqual(get.call_count, calls)

    def test_cache_expires_after_ttl(self):
        clock = [1000.0]
        with mock.patch.object(app.time, 'monotonic', side_effect=lambda: clock[0]), \
             mock.patch.object(app.requests, 'get',
                               side_effect=_router({'results.json': _season_results_page(self.SEASON)})) as get:
            app.get_completed_rounds_for_chat()
            first = get.call_count
            clock[0] += app.CACHE_TTL - 1
            app.get_completed_rounds_for_chat()
            self.assertEqual(get.call_count, first)
            clock[0] += 2
            app.get_completed_rounds_for_chat()
            self.assertGreater(get.call_count, first)

    def test_failures_are_not_cached(self):
        with mock.patch.object(app.requests, 'get', side_effect=app.requests.Timeout('slow')):
            with self.assertRaises(app.requests.Timeout):
                app.get_completed_rounds_for_chat()
        with mock.patch.object(app.requests, 'get',
                               side_effect=_router({'results.json': _season_results_page(self.SEASON)})):
            self.assertEqual(app.get_completed_rounds_for_chat(), [1, 2, 5])

    def test_pagination_is_bounded(self):
        # A 'total' that never shrinks must not loop forever.
        page = _season_results_page({1: [('mercedes', 'Mercedes', 25)]}, total=10 ** 9)
        with mock.patch.object(app.requests, 'get', side_effect=_router({'results.json': page})) as get:
            with self.assertRaises(RuntimeError):
                app.get_completed_rounds_for_chat()
        self.assertEqual(get.call_count, jolpica.MAX_PAGES)

    def test_no_results_yet(self):
        empty = {'MRData': {'total': '0', 'RaceTable': {'Races': []}}}
        with mock.patch.object(app.requests, 'get', side_effect=_router({'results.json': empty})):
            self.assertEqual(app.get_completed_rounds_for_chat(), [])


# ------------------------------------------------------------- /predict

class PredictTests(CacheResetMixin, unittest.TestCase):

    # Round 1: Mercedes 30 of 40 points; round 2: Ferrari 30 of 40.
    SEASON = {
        1: [('mercedes', 'Mercedes', 25), ('ferrari', 'Ferrari', 10), ('mercedes', 'Mercedes', 5),
            ('haas', 'Haas F1 Team', 0)],
        2: [('ferrari', 'Ferrari', 25), ('mercedes', 'Mercedes', 10), ('ferrari', 'Ferrari', 5),
            ('haas', 'Haas F1 Team', 0)],
    }
    OK = 'driver=RUS&grid=2&gap=0.15&champ=3'

    def setUp(self):
        super().setUp()
        self.client = app.app.test_client()
        self.model = mock.Mock()
        self.model.predict_proba.return_value = np.array([[0.3, 0.7]])
        self.model.predict.return_value = np.array([1])
        patches = [
            mock.patch.object(app, 'model', self.model),
            mock.patch.object(app.requests, 'get',
                              side_effect=_router({'results.json': _season_results_page(self.SEASON)})),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def expected_form(self, team):
        shares = {'mercedes': [0.75, 0.25], 'ferrari': [0.25, 0.75], 'haas': [0.0, 0.0]}[team]
        # EWM with halflife 3 over two rounds: weights 0.5**(1/3) for round 1, 1 for round 2.
        a = 0.5 ** (1 / 3)
        return (a * shares[0] + shares[1]) / (a + 1)

    def test_team_form_is_computed_server_side(self):
        resp = self.client.get(f'/predict?{self.OK}&constructor=Mercedes')
        self.assertEqual(resp.status_code, 200)
        body = resp.get_json()
        self.assertEqual(body['constructor'], 'mercedes')
        self.assertAlmostEqual(body['team_form'], self.expected_form('mercedes'), places=4)
        self.assertEqual(body['podium'], 1)
        self.assertEqual(body['probability'], 0.7)

        features = self.model.predict_proba.call_args.args[0]
        self.assertEqual(features.shape, (1, 4))
        grid, gap, form, champ = features[0]
        self.assertEqual((grid, gap, champ), (2, 0.15, 3))
        self.assertAlmostEqual(form, self.expected_form('mercedes'), places=6)

    def test_recent_round_weighs_more(self):
        ferrari = self.client.get(f'/predict?{self.OK}&constructor=Ferrari').get_json()['team_form']
        mercedes = self.client.get(f'/predict?{self.OK}&constructor=Mercedes').get_json()['team_form']
        self.assertGreater(ferrari, mercedes)  # Ferrari won the latest round

    def test_constructor_lookup_accepts_name_or_id_any_case(self):
        for value in ['Haas F1 Team', 'haas', 'HAAS', ' haas f1 team ']:
            resp = self.client.get(f'/predict?{self.OK}&constructor={value}')
            self.assertEqual(resp.status_code, 200, value)
            self.assertEqual(resp.get_json()['constructor'], 'haas')
            self.assertEqual(resp.get_json()['team_form'], 0.0)

    def test_unknown_constructor_is_400(self):
        resp = self.client.get(f'/predict?{self.OK}&constructor=NotATeam')
        self.assertEqual(resp.status_code, 400)
        self.assertIn('Unknown constructor', resp.get_json()['error'])
        self.assertEqual(resp.get_json()['valid_constructors'], ['ferrari', 'haas', 'mercedes'])
        self.model.predict_proba.assert_not_called()

    def test_jolpica_down_is_503(self):
        with mock.patch.object(app.requests, 'get', side_effect=app.requests.ConnectionError('down')):
            resp = self.client.get(f'/predict?{self.OK}&constructor=Mercedes')
        self.assertEqual(resp.status_code, 503)
        self.model.predict_proba.assert_not_called()

    def test_jolpica_is_cached_between_requests(self):
        self.client.get(f'/predict?{self.OK}&constructor=Mercedes')
        calls = app.requests.get.call_count
        self.client.get(f'/predict?{self.OK}&constructor=Ferrari')
        self.assertEqual(app.requests.get.call_count, calls)

    def test_missing_or_malformed_params_are_400(self):
        cases = [
            'grid=2&gap=0.1&champ=3',                            # no constructor
            'gap=0.1&champ=3&constructor=Mercedes',              # no grid
            'grid=2&champ=3&constructor=Mercedes',               # no gap
            'grid=2&gap=0.1&constructor=Mercedes',               # no champ
            'grid=two&gap=0.1&champ=3&constructor=Mercedes',
            'grid=2&gap=abc&champ=3&constructor=Mercedes',
            'grid=2&gap=nan&champ=3&constructor=Mercedes',
            'grid=2&gap=inf&champ=3&constructor=Mercedes',
            'grid=0&gap=0.1&champ=3&constructor=Mercedes',
            'grid=2&gap=-1&champ=3&constructor=Mercedes',
            'grid=2&gap=0.1&champ=0&constructor=Mercedes',
            'grid=2.5&gap=0.1&champ=3&constructor=Mercedes',
            'grid=&gap=0.1&champ=3&constructor=Mercedes',
        ]
        for qs in cases:
            resp = self.client.get(f'/predict?{qs}')
            self.assertEqual(resp.status_code, 400, qs)
            self.assertIn('error', resp.get_json())
        self.model.predict_proba.assert_not_called()

    def test_real_model_accepts_feature_vector(self):
        # The exported race_model.pkl takes [grid, gap, team_form, champ].
        with mock.patch.object(app, 'model', app.joblib.load('race_model.pkl')):
            resp = self.client.get(f'/predict?{self.OK}&constructor=Mercedes')
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(0 <= resp.get_json()['probability'] <= 1)


# -------------------------------------------------------- /predict_tire

class PredictTireTests(unittest.TestCase):
    """Runs against the exported tire model and lookup tables."""

    def setUp(self):
        self.client = app.app.test_client()
        inv_race = {v: k for k, v in app.race_map.items()}
        inv_comp = {v: k for k, v in app.compound_map.items()}
        race_num, comp_num = sorted(app.valid_combinations)[0]
        self.race, self.compound = inv_race[race_num], inv_comp[comp_num]
        self.max_life = app.MAX_TYRE_LIFE[self.race][self.compound]

    def get(self, **params):
        base = {'tyre_life': 5, 'compound': self.compound, 'race': self.race, 'stint': 1}
        base.update(params)
        return self.client.get('/predict_tire', query_string={k: v for k, v in base.items()
                                                              if v is not None})

    def test_valid_prediction(self):
        resp = self.get()
        self.assertEqual(resp.status_code, 200, resp.get_json())
        body = resp.get_json()
        self.assertEqual((body['compound'], body['race'], body['tyre_life'], body['stint']),
                         (self.compound, self.race, 5, 1))
        self.assertIsInstance(body['predicted_delta_seconds'], float)
        self.assertIn("lap-time gap to the race's fastest lap (fuel-corrected)", body['description'])
        for word in ('wear', 'degradation'):
            self.assertNotIn(word, body['description'].lower())

    def test_compound_is_case_insensitive_and_stint_defaults_to_1(self):
        resp = self.get(compound=self.compound.lower(), stint=None)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()['stint'], 1)

    def test_older_tyre_is_never_faster(self):
        deltas = [self.get(tyre_life=t).get_json()['predicted_delta_seconds']
                  for t in range(2, self.max_life + 1)]
        self.assertTrue(all(b >= a for a, b in zip(deltas, deltas[1:])), deltas)

    def test_tyre_life_at_limit_ok_above_limit_400(self):
        self.assertEqual(self.get(tyre_life=self.max_life).status_code, 200)
        resp = self.get(tyre_life=self.max_life + 1)
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()['max_reliable_tyre_life'], self.max_life)

    def test_limit_is_per_circuit(self):
        # Find a compound whose limit differs between two circuits.
        by_compound = {}
        for race, limits in app.MAX_TYRE_LIFE.items():
            for compound, life in limits.items():
                by_compound.setdefault(compound, []).append((life, race))
        compound, pairs = next((c, sorted(p)) for c, p in by_compound.items()
                               if len({life for life, _ in p}) > 1)
        (short_life, short_race), (long_life, long_race) = pairs[0], pairs[-1]
        age = short_life + 1
        self.assertEqual(self.get(compound=compound, race=long_race, tyre_life=age).status_code, 200)
        resp = self.get(compound=compound, race=short_race, tyre_life=age)
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()['max_reliable_tyre_life'], short_life)
        self.assertIn(short_race, resp.get_json()['error'])

    def test_every_valid_pair_has_a_limit(self):
        inv_race = {v: k for k, v in app.race_map.items()}
        inv_comp = {v: k for k, v in app.compound_map.items()}
        for race_num, comp_num in app.valid_combinations:
            self.assertGreater(app.MAX_TYRE_LIFE[inv_race[race_num]][inv_comp[comp_num]], 1)

    def test_unknown_compound_or_race(self):
        for params in [{'compound': 'SUPERSOFT'}, {'race': 'Nowhere Grand Prix'}]:
            resp = self.get(**params)
            self.assertEqual(resp.status_code, 400, params)
            self.assertEqual(resp.get_json()['error'], 'Unknown compound or race')

    def test_compound_without_training_data_for_race(self):
        comp_num = app.compound_map['WET']
        self.assertNotIn((app.race_map[self.race], comp_num), app.valid_combinations)
        resp = self.get(compound='WET')
        self.assertEqual(resp.status_code, 400)
        self.assertIn('no reliable training data', resp.get_json()['error'])

    def test_missing_or_malformed_params_are_400(self):
        cases = [
            {'tyre_life': None}, {'compound': None}, {'race': None},
            {'tyre_life': 'ten'}, {'tyre_life': '5.5'}, {'tyre_life': 0}, {'tyre_life': -3},
            {'stint': 'x'}, {'stint': 0}, {'compound': ''},
        ]
        for params in cases:
            resp = self.get(**params)
            self.assertEqual(resp.status_code, 400, params)
            self.assertIn('error', resp.get_json())


# ---------------------------------------------------------------- /chat

class ChatPromptTests(unittest.TestCase):

    def setUp(self):
        app.conversations.clear()
        app._chat_hits.clear()
        app._chat_day.clear()
        self.client = app.app.test_client()

    def test_system_prompt_rules(self):
        fake_gemini = mock.Mock()
        fake_gemini.models.generate_content.return_value = mock.Mock(text='answer')
        with mock.patch.object(app, 'gemini_api_key', 'test-key'), \
             mock.patch.object(app, 'gemini_client', fake_gemini), \
             mock.patch.object(app, 'fetch_race_context', return_value='CTX-MARKER'):
            resp = self.client.post('/chat', json={'message': 'Who leads?', 'session_id': 's1'})

        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()['response'], 'answer')

        sent = fake_gemini.models.generate_content.call_args.kwargs['contents']
        prompt = sent[0]['parts'][0]['text']
        self.assertIn('CTX-MARKER', prompt)
        self.assertIn('User question: Who leads?', prompt)
        self.assertIn('Never refuse a general F1 knowledge question', prompt)
        self.assertIn('identify exactly ONE leader', prompt)
        self.assertIn('Do not say multiple drivers would simultaneously take the lead', prompt)
        self.assertEqual([m['role'] for m in app.conversations['s1']], ['user', 'model'])

    def test_missing_message_is_rejected(self):
        with mock.patch.object(app, 'gemini_api_key', 'test-key'):
            resp = self.client.post('/chat', json={'session_id': 's2'})
        self.assertEqual(resp.status_code, 400)

    def post(self, body, ip='1.1.1.1'):
        fake = mock.Mock()
        fake.models.generate_content.return_value = mock.Mock(text='answer')
        with mock.patch.object(app, 'gemini_api_key', 'test-key'), \
             mock.patch.object(app, 'gemini_client', fake), \
             mock.patch.object(app, 'fetch_race_context', return_value='CTX'):
            resp = self.client.post('/chat', json=body, headers={'X-Forwarded-For': ip})
        return resp, fake

    def test_bad_bodies_never_reach_gemini(self):
        for body in ([], {'message': 5}, {'message': '  '}, {'message': 'x' * 501},
                     {'message': 'hi', 'session_id': ['a']}):
            resp, fake = self.post(body)
            self.assertEqual(resp.status_code, 400, body)
            fake.models.generate_content.assert_not_called()

    def test_per_visitor_limit(self):
        for _ in range(app.CHAT_PER_MINUTE):
            self.assertEqual(self.post({'message': 'hi'})[0].status_code, 200)
        resp, fake = self.post({'message': 'hi'})
        self.assertEqual(resp.status_code, 429)
        fake.models.generate_content.assert_not_called()
        self.assertEqual(self.post({'message': 'hi'}, ip='2.2.2.2')[0].status_code, 200)

    def test_limits_reset_with_time(self):
        for i in range(app.CHAT_PER_DAY):
            self.assertTrue(app.chat_allowed(f'ip{i}', now=0))
        self.assertFalse(app.chat_allowed('new', now=120))
        self.assertTrue(app.chat_allowed('new', now=86400))

    def test_history_is_capped_and_starts_with_user(self):
        for i in range(15):
            _, fake = self.post({'message': f'q{i}', 'session_id': 's'}, ip=str(i))
            sent = fake.models.generate_content.call_args.kwargs['contents']
            self.assertEqual(sent[0]['role'], 'user')
        self.assertEqual(len(app.conversations['s']), app.MAX_TURNS)

    def test_gemini_error_is_not_leaked(self):
        fake = mock.Mock()
        fake.models.generate_content.side_effect = RuntimeError('secret detail')
        with mock.patch.object(app, 'gemini_api_key', 'k'), mock.patch.object(app, 'gemini_client', fake), \
             mock.patch.object(app, 'fetch_race_context', return_value='CTX'):
            resp = self.client.post('/chat', json={'message': 'hi', 'session_id': 'e'})
        self.assertEqual(resp.status_code, 502)
        self.assertNotIn('secret', resp.get_data(as_text=True))
        self.assertEqual(app.conversations['e'], [])


if __name__ == '__main__':
    unittest.main()
