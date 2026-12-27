"""Post-hoc text correction via MLX-LM (punctuation, grammar).

Loads the model lazily on first call. Falls back to returning the input
text unchanged on any error. Runs synchronously in the transcriber thread,
so keep the model small (~1B params) to stay under ~500ms per segment.
"""

from __future__ import annotations

import logging
import threading

log = logging.getLogger(__name__)

MODEL_ID = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"

_lock = threading.Lock()
_load_failed = False


def _load() -> tuple | None:
    """`(model, tokenizer)` via le cache partagé, None si indisponible.

    Rien n'est gardé ici : une référence propre au correcteur empêcherait le
    cache de rendre les poids inactifs, et les doublerait au rechargement.

    Le verrou de latch reste local : `_load_failed` est propre au correcteur,
    qui doit se désactiver définitivement après un échec — le résumeur, lui,
    a le droit de réessayer.
    """
    global _load_failed
    if _load_failed:
        return None
    with _lock:
        try:
            from benji.llm import model_cache

            return model_cache.load(MODEL_ID)
        except Exception as e:  # noqa: BLE001 — chargement mlx-lm : désactive la correction
            log.warning("Disabled (%s)", e)
            _load_failed = True
            return None


def correct(text: str, language: str | None = "fr") -> str:
    """Return a lightly corrected version of *text*, or *text* unchanged on error."""
    if not text or len(text.strip()) < 3:
        return text
    loaded = _load()
    if loaded is None:
        return text
    model, tokenizer = loaded

    try:
        from benji.llm import mlx_runner

        lang = "français" if language in (None, "fr") else language
        messages = [
            {
                "role": "system",
                "content": (
                    f"Tu corriges des transcriptions vocales en {lang}. "
                    "Corrige UNIQUEMENT la ponctuation, les majuscules et les fautes "
                    "d'accord évidentes. Ne reformule JAMAIS. Réponds avec le texte corrigé seul, sans commentaire."
                ),
            },
            {"role": "user", "content": text},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # Génération sur le fil MLX (cf. benji/llm/mlx_runner.py) : le thread STT
        # d'où l'on vient n'a pas le droit de toucher au stream de mlx-lm.
        output = mlx_runner.generate(model, tokenizer, prompt, len(text) + 50)
        corrected = output.strip().strip('"').strip()
        # Safety: reject if the model invented a much longer response
        if not corrected or len(corrected) > 2 * len(text) + 40:
            return text
        return corrected
    except Exception as e:  # noqa: BLE001 — inférence : le texte brut reste
        log.warning("Skipped: %s", e)
        return text
