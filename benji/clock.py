"""L'heure de Benji : **heure locale murale, sans fuseau**, partout.

C'est la convention de tous les fichiers de données (`history.jsonl`,
`meetings.json`, index des résumés) depuis le début : un horodatage dit l'heure
qu'affichait l'horloge de la réunion. Un seul module la porte, et la règle ruff
`DTZ` interdit de la contourner ailleurs — sans quoi un `datetime.now(UTC)`
glissé dans un coin finirait comparé à une date naïve et lèverait `TypeError`
(que `history.get_since`, par exemple, avale : l'entrée disparaissait du
résumé sans un mot).

Passer à des dates avec fuseau (utile le jour où l'historique se synchronise
entre postes, `/v1/history`, gelé) sera une **migration de format** à décider :
d'ici là, `parse()` accepte déjà un horodatage avec fuseau et le ramène à
l'heure locale, pour que des données venues d'ailleurs ne cassent rien.
"""

from __future__ import annotations

from datetime import date, datetime

# Clé de tri pour une entrée sans horodatage lisible : avant tout le reste.
EARLIEST = datetime.min  # noqa: DTZ901 — naïve par convention, cf. module


def now() -> datetime:
    return datetime.now()  # noqa: DTZ005 — heure locale murale, cf. module


def today() -> date:
    return date.today()  # noqa: DTZ011


def from_timestamp(ts: float) -> datetime:
    return datetime.fromtimestamp(ts)  # noqa: DTZ006


def strptime(value: str, fmt: str) -> datetime:
    return datetime.strptime(value, fmt)  # noqa: DTZ007


def parse(value: str) -> datetime:
    """Lit un horodatage ISO ; un fuseau éventuel est ramené à l'heure locale.

    Lève `ValueError`/`TypeError` comme `datetime.fromisoformat` sur une
    valeur illisible — les appelants savent déjà les traiter.
    """
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt
