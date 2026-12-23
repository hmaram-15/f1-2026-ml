from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import json
import math
import numpy as np
import os
import time
from collections import OrderedDict, deque
from dotenv import load_dotenv
from google import genai
import requests

import jolpica
import team_form

load_dotenv()
gemini_api_key = os.getenv('GEMINI_API_KEY')
gemini_client = genai.Client(api_key=gemini_api_key) if gemini_api_key else None

# Store conversations in memory, keyed by session_id
conversations = OrderedDict()
MAX_SESSIONS = 200         # oldest conversation is dropped past this
MAX_TURNS = 12             # messages kept per conversation, user and model
MAX_MESSAGE_CHARS = 500

# /chat spends Gemini quota, so it is limited per visitor and overall.
# Counts live in memory: they are per worker process and reset on restart.
CHAT_PER_MINUTE = 6        # per IP address
CHAT_PER_DAY = 300         # all visitors together
_chat_hits = {}
_chat_day = deque()


def chat_allowed(ip, now=None):
    """Record one chat request; False if the visitor or the whole site is over its limit."""
    now = time.monotonic() if now is None else now
    while _chat_day and now - _chat_day[0] >= 86400:
        _chat_day.popleft()
    for key in [k for k, hits in _chat_hits.items() if now - hits[-1] >= 60]:
        del _chat_hits[key]
    recent = [t for t in _chat_hits.get(ip, []) if now - t < 60]
    if len(recent) >= CHAT_PER_MINUTE or len(_chat_day) >= CHAT_PER_DAY:
        return False
    _chat_hits[ip] = recent + [now]
    _chat_day.append(now)
    return True

JOLPICA_BASE = jolpica.JOLPICA_BASE
SEASON = 2026
CACHE_TTL = 600  # seconds; Jolpica data only changes after a session

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024
CORS(app, origins=os.getenv('ALLOWED_ORIGINS', 'https://f1-2026-analytics.netlify.app').split(','))

# Load race prediction model. Features: [grid, gap, team_form, champ]
model = joblib.load('race_model.pkl')

# Load tire model: predicted lap-time gap to the race's fastest lap (fuel-corrected)
tire_model = joblib.load('tire_model.pkl')
race_map = joblib.load('race_map.pkl')
compound_map = joblib.load('compound_map.pkl')
valid_combinations = joblib.load('valid_combinations.pkl')

# Max reliable TyreLife per circuit and compound: 95th percentile of the
# training laps, written by tire_analysis.py as {race: {compound: laps}}.
with open('max_tyre_life.json') as f:
    MAX_TYRE_LIFE = json.load(f)


_cache = {}


def cached(key, fn, ttl=CACHE_TTL):
    """Return fn() and reuse it for ttl seconds. Failures are not cached."""
    now = time.monotonic()
    hit = _cache.get(key)
    if hit and now - hit[0] < ttl:
        return hit[1]
    value = fn()
    _cache[key] = (now, value)
    return value


def season_results():
    """All completed 2026 race results, one row per driver-race (cached)."""
    return cached('results', lambda: team_form.results_frame(
        jolpica.fetch_races(SEASON, 'results')))


def current_team_form():
    """(form by constructorId, lookup from lower-cased name or id to constructorId)."""
    def build():
        results = season_results()
        form = team_form.current_form(results)
        lookup = {}
        for cid, name in results[['constructor', 'constructor_name']].drop_duplicates().values:
            lookup[cid.lower()] = cid
            lookup[name.lower()] = cid
        return form, lookup
    return cached('team_form', build)


def season_complete(latest_round):
    """True when the latest completed round is the last one on the calendar."""
    try:
        return latest_round >= cached('schedule', lambda: jolpica.scheduled_rounds(SEASON))
    except Exception:
        return False


class BadParam(ValueError):
    pass


@app.errorhandler(BadParam)
def bad_param(e):
    return jsonify({'error': str(e)}), 400


def param(name, cast=str, required=True, default=None, minimum=None, maximum=None):
    """Read a query parameter; raise BadParam (-> 400) if missing or malformed."""
    raw = request.args.get(name)
    if raw is None or raw.strip() == '':
        if required:
            raise BadParam(f'Missing required parameter: {name}')
        return default
    try:
        value = cast(raw.strip())
    except (TypeError, ValueError):
        raise BadParam(f'Invalid value for {name}: {raw!r}')
    if isinstance(value, float) and not math.isfinite(value):
        raise BadParam(f'Invalid value for {name}: {raw!r}')
    if minimum is not None and value < minimum:
        raise BadParam(f'{name} must be at least {minimum}')
    if maximum is not None and value > maximum:
        raise BadParam(f'{name} must be at most {maximum}')
    return value


def fetch_race_context():
    """Fetch current championship standings and latest race results from Jolpica"""
    try:
        rounds = get_completed_rounds_for_chat()
        if not rounds:
            return "(No 2026 race data available yet)"

        latest_round = max(rounds)

        # Get standings after the latest round
        standings_url = f"{JOLPICA_BASE}/2026/{latest_round}/driverStandings.json"
        standings_resp = requests.get(standings_url, timeout=5)
        standings_data = standings_resp.json()

        # Get results from the latest round
        results_url = f"{JOLPICA_BASE}/2026/{latest_round}/results.json"
        results_resp = requests.get(results_url, timeout=5)
        results_data = results_resp.json()

        standings_list = standings_data.get('MRData', {}).get('StandingsTable', {}).get('StandingsLists', [])
        results_list = results_data.get('MRData', {}).get('RaceTable', {}).get('Races', [])

        # All drivers, up to 20
        all_standings = standings_list[0].get('DriverStandings', [])[:20] if standings_list else []

        # All finishers
        all_results = results_list[0].get('Results', [])[:20] if results_list else []

        standings_str = "\n".join([
            f"{s.get('position')}. {s['Driver'].get('code', 'N/A')} ({s['Driver']['familyName']}) - {s.get('points')} pts, {s.get('wins')} wins"
            for s in all_standings
        ])

        results_str = "\n".join([
            f"{r.get('position')}. {r['Driver'].get('code', 'N/A')} ({r['Driver']['familyName']}) - {r.get('points')} pts"
            for r in all_results
        ])

        if season_complete(latest_round):
            heading = f"Final 2026 F1 Championship standings (season complete, {latest_round} rounds):"
        else:
            heading = f"Current 2026 F1 Championship (after Round {latest_round}):"

        context = f"""
{heading}

**Full Driver Standings:**
{standings_str}

**Latest Race Results (Round {latest_round}):**
{results_str}
"""
        return context
    except Exception as e:
        return f"(Live data unavailable: {e})"


def get_completed_rounds_for_chat():
    """Rounds of 2026 with results. Uses the cached, time-limited season fetch."""
    results = season_results()
    if results.empty:
        return []
    return sorted(int(r) for r in results['round'].unique())


@app.route('/predict', methods=['GET'])
def predict():
    driver = param('driver', required=False)
    grid = param('grid', int, minimum=1, maximum=30)
    gap = param('gap', float, minimum=0)
    constructor = param('constructor')
    champ = param('champ', int, minimum=1)

    try:
        form, lookup = current_team_form()
    except Exception as e:
        return jsonify({'error': f'Team form unavailable: {e}'}), 503

    constructor_id = lookup.get(constructor.strip().lower())
    if constructor_id is None:
        return jsonify({
            'error': f'Unknown constructor: {constructor!r}',
            'valid_constructors': sorted({v for v in lookup.values()}),
        }), 400

    features = np.array([[grid, gap, float(form.get(constructor_id, 0.0)), champ]])
    podium_prob = model.predict_proba(features)[0][1]
    podium_pred = int(model.predict(features)[0])
    
    return jsonify({
        'driver': driver,
        'constructor': constructor_id,
        'team_form': round(float(features[0][2]), 4),
        'podium': podium_pred,
        'probability': round(float(podium_prob), 3)
    })


@app.route('/predict_tire', methods=['GET'])
def predict_tire():
    tyre_life = param('tyre_life', int, minimum=1)
    compound = param('compound').upper()
    race = param('race')
    stint = param('stint', int, required=False, default=1, minimum=1)
    
    compound_num = compound_map.get(compound, -1)
    race_num = race_map.get(race, -1)
    
    if compound_num == -1 or race_num == -1:
        return jsonify({'error': 'Unknown compound or race'}), 400

    if (race_num, compound_num) not in valid_combinations:
        return jsonify({'error': f'{compound} has no reliable training data for {race} — try a different compound or race'}), 400

    max_life = MAX_TYRE_LIFE.get(race, {}).get(compound, 0)
    if max_life == 0:
        return jsonify({'error': f'{compound} tires have no reliable 2026 data for {race}'}), 400

    if tyre_life > max_life:
        return jsonify({
            'error': f'{compound} tires rarely exceeded {max_life} laps at the {race} — prediction would be unreliable extrapolation',
            'max_reliable_tyre_life': max_life
        }), 400
    
    features = np.array([[tyre_life, compound_num, race_num, stint]])
    delta_pred = tire_model.predict(features)[0]
    
    return jsonify({
        'compound': compound,
        'race': race,
        'tyre_life': tyre_life,
        'stint': stint,
        'predicted_delta_seconds': round(float(delta_pred), 3),
        'description': "Predicted lap-time gap to the race's fastest lap (fuel-corrected), in seconds",
    })


@app.route('/chat', methods=['POST'])
def chat():
    if not gemini_api_key:
        return jsonify({'error': 'Gemini API key not configured'}), 500
    
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'error': 'Send a JSON object with a message'}), 400
    user_message = data.get('message')
    session_id = data.get('session_id', 'default')

    if not isinstance(user_message, str) or not user_message.strip():
        return jsonify({'error': 'No message provided'}), 400
    if len(user_message) > MAX_MESSAGE_CHARS:
        return jsonify({'error': f'Questions can be up to {MAX_MESSAGE_CHARS} characters'}), 400
    if not isinstance(session_id, str) or len(session_id) > 64:
        return jsonify({'error': 'Invalid session_id'}), 400

    # Render's proxy puts the visitor's address first in X-Forwarded-For
    ip = request.headers.get('X-Forwarded-For', request.remote_addr or '').split(',')[0].strip()
    if not chat_allowed(ip):
        return jsonify({'error': 'Too many questions right now. Wait a minute and try again.'}), 429

    if session_id not in conversations:
        conversations[session_id] = []
        while len(conversations) > MAX_SESSIONS:
            conversations.popitem(last=False)
    history = conversations[session_id]
    
    race_context = fetch_race_context()
    
    system_context = f"""You are an F1 2026 season analyst. Use this live data to answer questions about the CURRENT 2026 season:

{race_context}

Rules:
- For questions about 2026 standings, points, or race results, use ONLY the live data above — do not guess or fabricate numbers not present in the data.
- For general F1 knowledge (rules, history, past champions, track info, DRS zones, race regulations, etc.), use your own knowledge freely and clearly label it as general knowledge rather than live 2026 data. Never refuse a general F1 knowledge question just because it's not in the live data — you have that knowledge, just be clear about the source.
- When doing hypothetical math (e.g. "if driver X scores 0 points in the next N races, who leads the championship"), calculate each relevant driver's maximum possible points, rank them, and identify exactly ONE leader — the single highest scorer. Do not say multiple drivers would simultaneously take the lead.
- If the live data doesn't cover something (e.g., constructor standings, pit stop counts, fastest laps), say so clearly and do not fabricate specifics.

Answer the user's question about F1 2026 based on this data and your general F1 knowledge, following the rules above."""
    
    history.append({
        'role': 'user',
        'parts': [{'text': f"{system_context}\n\nUser question: {user_message}"}]
    })

    try:
        response = gemini_client.models.generate_content(
            model='gemini-2.5-flash',
            contents=history[-(MAX_TURNS - 1):]
        )
        if not response.text:
            raise ValueError('empty response')
    except Exception:
        history.pop()  # keep user and model turns alternating
        app.logger.exception('Gemini request failed')
        return jsonify({'error': 'The AI service could not answer. Try again shortly.'}), 502

    history.append({'role': 'model', 'parts': [{'text': response.text}]})
    del history[:-MAX_TURNS]

    return jsonify({
        'response': response.text,
        'context_used': race_context[:200]
    })


@app.route('/races', methods=['GET'])
def races():
    return jsonify(list(race_map.keys()))


@app.route('/compounds', methods=['GET'])
def compounds():
    return jsonify(list(compound_map.keys()))


if __name__ == '__main__':
    app.run(debug=os.getenv('FLASK_DEBUG') == '1')