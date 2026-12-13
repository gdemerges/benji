"""Background thread that periodically summarizes recent transcription."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from datetime import datetime

log = logging.getLogger(__name__)

from benji import clock, meetings
from benji.history import TranscriptionHistory
from benji.llm.summarizer import summarize


class LiveSummarizer:
    def __init__(
        self,
        interval_seconds: int,
        session_start: datetime,
        on_summary: Callable[[str, datetime], None],
        on_summary_chunk: Callable[[str], None] | None = None,
        on_summary_start: Callable[[datetime], None] | None = None,
        min_new_entries: int = 3,
    ):
        self.interval = interval_seconds
        self.session_start = session_start
        self.on_summary = on_summary
        self.on_summary_chunk = on_summary_chunk
        self.on_summary_start = on_summary_start
        self.min_new_entries = min_new_entries
        self.history = TranscriptionHistory()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_run_at = session_start

    def start(self) -> None:
        if self.interval <= 0:
            return
        self._thread = threading.Thread(target=self._run, daemon=True, name="LiveSummary")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            self._tick()

    def _tick(self) -> None:
        """Une passe : résume ce qui a été dit depuis la précédente, s'il y a de quoi."""
        try:
            # Le curseur avance jusqu'à l'instant de la **lecture**, pas jusqu'à
            # la fin de la génération : ce qui est dit pendant que le modèle
            # rédige (plusieurs secondes) porte un horodatage antérieur, et
            # aurait sinon échappé à tous les résumés suivants.
            read_at = clock.now()
            # Cantonné à la réunion en cours : un résumé « live » ne doit
            # pas mélanger ce qui vient d'être dit avec la réunion précédente.
            meeting_id = meetings.current_meeting_id()
            entries = [
                e for e in self.history.get_since(self._last_run_at)
                if meeting_id is None or e.get("meeting") == meeting_id
            ]
            if len(entries) < self.min_new_entries:
                return
            if self.on_summary_start is not None:
                self.on_summary_start(clock.now())
            summary = summarize(entries, on_token=self.on_summary_chunk)
            if summary:
                self.on_summary(summary, clock.now())
                self._last_run_at = read_at
        except Exception as e:  # noqa: BLE001 — un résumé raté ne tue pas le fil
            # Pas de texte ici : `e` vient du modèle ou de l'historique, jamais
            # du contenu — mais un résumé raté ne doit pas tuer le fil.
            log.error("Résumé en direct impossible : %s", type(e).__name__)
