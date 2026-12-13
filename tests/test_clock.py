"""Convention d'heure : locale, murale, sans fuseau — cf. benji/clock.py."""

from datetime import UTC, datetime, timedelta

from benji import clock
from benji.history import TranscriptionHistory


def test_now_est_naif():
    assert clock.now().tzinfo is None


def test_parse_ramene_un_fuseau_a_l_heure_locale():
    aware = datetime(2026, 12, 13, 9, 0, tzinfo=UTC)
    parsed = clock.parse(aware.isoformat())
    assert parsed.tzinfo is None
    assert parsed == aware.astimezone().replace(tzinfo=None)
    assert clock.parse("2026-12-13T10:00:00") == datetime(2026, 12, 13, 10, 0)


def test_un_horodatage_avec_fuseau_n_est_plus_perdu_par_get_since(tmp_path):
    """Régression : comparé à une date naïve, il levait TypeError, avalé par
    `get_since` — l'entrée disparaissait du résumé en direct sans un mot."""
    path = tmp_path / "history.jsonl"
    history = TranscriptionHistory(path=path)
    since = clock.now() - timedelta(hours=1)
    stamp = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
    path.write_text(f'{{"timestamp": "{stamp}", "text": "venue d\'ailleurs", "meeting": "m"}}\n')
    assert [e["text"] for e in history.get_since(since)] == ["venue d'ailleurs"]
