"""Métriques du banc STT — **pures**, sans modèle ni audio.

Le taux d'erreur se calcule sur du texte *normalisé* : sans ça, la typographie
française de `postprocessing.py` (insécables, guillemets) ou une majuscule de
début de phrase compteraient comme des erreurs de reconnaissance, et le banc
mesurerait la mise en forme au lieu de l'oreille du moteur.
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from dataclasses import dataclass

# Apostrophes et traits d'union séparent les mots : « l'équipe » → « l équipe ».
# Sinon une élision ratée (« le équipe ») compterait pour une seule erreur au
# lieu de deux, et inversement selon le moteur.
_SEPARATORS = re.compile(r"['’`\-‐‑–—]")
_NON_WORD = re.compile(r"[^\w\s]", re.UNICODE)
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Minuscules, ponctuation retirée, espaces (insécables compris) unifiés.

    Les accents sont **gardés** : « a » et « à » ne sont pas le même mot, et un
    moteur qui les confond fait une vraie erreur.
    """
    text = unicodedata.normalize("NFC", text or "").lower()
    text = _SEPARATORS.sub(" ", text)
    text = _NON_WORD.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def edit_distance(ref: list, hyp: list) -> int:
    """Distance de Levenshtein (substitution, insertion, suppression à coût 1)."""
    if not ref:
        return len(hyp)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


@dataclass(frozen=True)
class ErrorRate:
    errors: int
    total: int

    @property
    def rate(self) -> float:
        # Référence vide : toute sortie est une erreur pure, rapportée à 1 mot.
        return self.errors / max(self.total, 1)

    def __add__(self, other: ErrorRate) -> ErrorRate:
        return ErrorRate(self.errors + other.errors, self.total + other.total)


def wer(reference: str, hypothesis: str) -> ErrorRate:
    """Taux d'erreur par mot, sur textes normalisés."""
    ref = normalize(reference).split()
    hyp = normalize(hypothesis).split()
    return ErrorRate(edit_distance(ref, hyp), len(ref))


def cer(reference: str, hypothesis: str) -> ErrorRate:
    """Taux d'erreur par caractère, espaces exclus.

    Plus parlant que le WER sur les noms propres : « Datadogue » contre
    « Datadog » est un mot faux mais un seul caractère.
    """
    ref = list(normalize(reference).replace(" ", ""))
    hyp = list(normalize(hypothesis).replace(" ", ""))
    return ErrorRate(edit_distance(ref, hyp), len(ref))


def percentile(values: list[float], p: float) -> float | None:
    """Percentile par interpolation linéaire ; None sur une liste vide."""
    if not values:
        return None
    if len(values) == 1:
        return float(values[0])
    return statistics.quantiles(values, n=100, method="inclusive")[round(p) - 1]
