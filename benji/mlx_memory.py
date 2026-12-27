"""Plafond du cache GPU de MLX, commun à tous les moteurs locaux.

MLX ne rend pas ses tampons au système : il les garde pour les réutiliser, et
son plafond par défaut est de l'ordre de la mémoire de la machine. Chaque passe
partielle décodant un tampon d'une longueur différente, presque aucun n'est
réutilisable : le cache montait à 6,2 Go en une minute de parole. Mesuré sur
M4 Pro (corpus `say`, empreinte du process, Whisper chargé) : 9,4 Go sans
plafond, 3,4 Go à 128 Mo, à WER identique et sans latence ajoutée. À 0, chaque
passe réalloue tout : le CPU triple. D'où un petit cache plutôt qu'aucun.
"""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

CACHE_LIMIT_BYTES = 128 * 1024 * 1024


def limit_cache() -> None:
    """Pose le plafond (global au process, idempotent). Jamais fatal."""
    try:
        import mlx.core as mx

        mx.set_cache_limit(CACHE_LIMIT_BYTES)
    except Exception as e:  # noqa: BLE001 — optimisation : l'app marche sans
        log.warning("Cache MLX non plafonné (%s)", e)
