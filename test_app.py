"""Tests for the chat context pipeline in app.py.

Covers:
- fetch_race_context(): returns full standings (all 20 drivers) and all
  finishers of the latest round as readable lines, not raw dicts.
- /chat: the system prompt carries the knowledge-sourcing and
  single-leader rules.

All Jolpica and Gemini calls are mocked; no network access is needed.
Run from anywhere:  python3 -m unittest test_app -v   (inside ML/)
"""
import os
import unittest
from unittest import mock

# app.py loads its .pkl files with relative paths at import time.
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import app  # noqa: E402


def _driver(i):
    return {'code': f'D{i:02d}', 'familyName': f'Driver{i}'}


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


def _fake_get(standings, results):
    def get(url, timeout=None):
        resp = mock.Mock()
        if url.endswith('driverStandings.json'):
            resp.json.return_value = standings
        elif url.endswith('results.json'):
            resp.json.return_value = results
        else:
            raise AssertionError(f'unexpected URL {url}')
        return resp
    return get


class FetchRaceContextTests(unittest.TestCase):

    def run_with(self, rounds, standings, results):
        with mock.patch.object(app, 'get_completed_rounds_for_chat', return_value=rounds), \
             mock.patch.object(app.requests, 'get', side_effect=_fake_get(standings, results)) as get:
            return app.fetch_race_context(), get

    def test_uses_latest_round(self):
        ctx, get = self.run_with([1, 2, 9, 4], _standings_payload(), _results_payload())
        urls = [c.args[0] for c in get.call_args_list]
        self.assertTrue(all('/2026/9/' in u for u in urls), urls)
        self.assertIn('after Round 9', ctx)
        self.assertIn('Latest Race Results (Round 9)', ctx)

    def test_includes_full_standings_capped_at_20(self):
        ctx, _ = self.run_with([3], _standings_payload(22), _results_payload(22))
        standings_block = ctx.split('**Full Driver Standings:**')[1].split('**Latest Race Results')[0]
        lines = [l for l in standings_block.strip().splitlines() if l]
        self.assertEqual(len(lines), 20)
        # Previously only the top 5 were sent; 7th and 20th must be present now.
        self.assertIn('7. D07 (Driver7) - 330 pts, 0 wins', ctx)
        self.assertIn('20. D20 (Driver20)', ctx)
        self.assertNotIn('21. D21', ctx)

    def test_includes_all_finishers_capped_at_20(self):
        ctx, _ = self.run_with([3], _standings_payload(), _results_payload(22))
        results_block = ctx.split('**Latest Race Results (Round 3):**')[1]
        lines = [l for l in results_block.strip().splitlines() if l]
        self.assertEqual(len(lines), 20)
        self.assertEqual(lines[0], '1. D01 (Driver1) - 24 pts')
        self.assertIn('4. D04 (Driver4) - 18 pts', ctx)  # beyond the old top-3 cut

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


class ChatPromptTests(unittest.TestCase):

    def setUp(self):
        app.conversations.clear()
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
        # General-knowledge questions must not be refused.
        self.assertIn('Never refuse a general F1 knowledge question', prompt)
        # Hypothetical math must name exactly one leader.
        self.assertIn('identify exactly ONE leader', prompt)
        self.assertIn('Do not say multiple drivers would simultaneously take the lead', prompt)

        # The exchange is stored for the session.
        self.assertEqual([m['role'] for m in app.conversations['s1']], ['user', 'model'])

    def test_missing_message_is_rejected(self):
        with mock.patch.object(app, 'gemini_api_key', 'test-key'):
            resp = self.client.post('/chat', json={'session_id': 's2'})
        self.assertEqual(resp.status_code, 400)


if __name__ == '__main__':
    unittest.main()
