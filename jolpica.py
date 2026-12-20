"""Small client for the Jolpica (Ergast-compatible) F1 API."""
import time

import requests

JOLPICA_BASE = "https://api.jolpi.ca/ergast/f1"
TIMEOUT = 10        # seconds per request
PAGE_LIMIT = 100    # Jolpica's maximum page size
MAX_PAGES = 50      # hard stop so a bad 'total' can never loop forever

_RACE_KEYS = {'results': 'Results', 'qualifying': 'QualifyingResults'}


def get_json(path, timeout=TIMEOUT, retries=5):
    """GET {JOLPICA_BASE}/{path}; retries with backoff when rate limited (429)."""
    for attempt in range(retries):
        resp = requests.get(f"{JOLPICA_BASE}/{path}", timeout=timeout)
        if resp.status_code == 429 and attempt < retries - 1:
            retry_after = resp.headers.get('Retry-After', '')
            time.sleep(float(retry_after) if retry_after.isdigit() else 2 ** (attempt + 1))
            continue
        resp.raise_for_status()
        return resp.json()


def fetch_races(season, kind, timeout=TIMEOUT):
    """Every race of a paginated season endpoint ('results' or 'qualifying').

    Returns {round: race_dict}. A race split across two pages is merged.
    """
    key = _RACE_KEYS[kind]
    races = {}
    offset = 0
    for _ in range(MAX_PAGES):
        data = get_json(f"{season}/{kind}.json?limit={PAGE_LIMIT}&offset={offset}", timeout)['MRData']
        for race in data['RaceTable']['Races']:
            entry = races.setdefault(int(race['round']), {**race, key: []})
            entry[key].extend(race.get(key, []))
        offset += PAGE_LIMIT
        if offset >= int(data['total']):
            return races
    raise RuntimeError(f'Jolpica {kind} pagination did not finish after {MAX_PAGES} pages')


def scheduled_rounds(season, timeout=TIMEOUT):
    """Number of rounds on the season calendar."""
    return int(get_json(f"{season}.json?limit={PAGE_LIMIT}", timeout)['MRData']['total'])
