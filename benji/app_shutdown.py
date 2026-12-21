"""Arrêt de l'app : signaux, puis extinction ordonnée des threads et des files.

Mixin de `BenjiApplication` (cf. `benji/app.py`). L'ordre de `shutdown()` est
le contrat : la source audio est coupée avant ses consommateurs, chaque étage
finit son travail avant que le suivant ne reçoive son sentinelle (la phrase en
cours traverse donc toute la chaîne), aucun `put` ne peut bloquer le thread Qt,
et c'est seulement une fois les threads rejoints qu'on demande s'il faut garder
ce qui attend, qu'on horodate la fin de la réunion et qu'on persiste les
statistiques.
"""

from __future__ import annotations

import logging
import signal
from queue import Empty, Full, Queue

from PySide6.QtCore import QTimer

log = logging.getLogger(__name__)


class ShutdownMixin:
    def _install_signal_handlers(self) -> None:
        self.app.aboutToQuit.connect(
            lambda: self.overlay.cleanup() if not self.overlay._shutting_down else None
        )
        # Les fenêtres secondaires n'emportent plus l'app (cf. _create_qapp) :
        # c'est la fermeture de la fenêtre principale qui quitte, elle seule.
        if self.main_window is not None:
            self.main_window.closed.connect(
                lambda: QTimer.singleShot(0, self._quit_if_running)
            )
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

    def _quit_if_running(self) -> None:
        """Quitte la boucle principale — et elle seule.

        Une fois sortie, `quit()` fermerait la boucle suivante : celle de la
        question « garder cette réunion ? », à la place de l'utilisateur.
        """
        if self._in_main_loop:
            self.app.quit()

    def _handle_signal(self, sig, frame) -> None:
        log.info("Interrupt received, shutting down...")
        # SIGTERM vient du système, personne n'est là pour répondre. Ctrl+C, si.
        if sig == signal.SIGTERM:
            self._ask_before_losing = False
        self.overlay.cleanup()
        QTimer.singleShot(0, self.app.quit)

    def _discard_display(self) -> None:
        """Après l'arrêt du bus, plus personne ne vide display_queue.

        Or ses `put` sont bloquants : le thread STT restait figé sur une file
        pleine et n'atteignait jamais sa fin de boucle — là où il verse ce que
        le correcteur n'a pas traité. On vide donc la file, et on la fait se
        vider à chaque écriture jusqu'à l'arrêt complet.
        """
        queue = self.display_queue
        if queue is None:
            return

        def drain() -> None:
            while True:
                try:
                    queue.get_nowait()
                except Empty:
                    return

        if hasattr(queue, "set_listener"):
            queue.set_listener(drain)
        drain()

    @staticmethod
    def _put_sentinel(q: Queue) -> None:
        """Pose le sentinelle d'arrêt sans jamais bloquer le thread Qt.

        Les files sont bornées : un consommateur bloqué les laisse pleines, et un
        `put` bloquant figerait la fermeture de l'app.
        """
        try:
            q.put(None, timeout=1.0)
        except Full:
            log.warning("File pleine à l'arrêt : sentinelle abandonnée")

    def shutdown(self) -> None:
        log.info("Shutting down...")
        if self.summary_worker is not None:
            self.summary_worker.shutdown()
        if self.bus is not None:
            self.bus.stop()
        self._discard_display()
        if self.live_summarizer:
            self.live_summarizer.stop()
        if self.meeting_titler is not None:
            self.meeting_titler.stop()
        if self.global_hotkeys is not None:
            self.global_hotkeys.unregister_all()
        if self.capture is not None:
            self.capture.stop()
        # Ordre : micro, puis mixeur, puis capture système — on coupe la source
        # avant le consommateur pour éviter que le mixeur tourne à vide.
        if self.mixer is not None:
            self.mixer.stop()
        if self.system_capture is not None:
            self.system_capture.stop()
        if self.audio_queue is not None:
            self._put_sentinel(self.audio_queue)
        self.stt_stopping.set()
        if self.remote_stt is not None:
            self.remote_stt.stop()
        # Le VAD d'abord : il clôt la phrase en cours et la dépose. Posé avant,
        # le sentinelle du STT la doublait et la dernière phrase était perdue.
        if self.vad_thread is not None:
            self.vad_thread.join(timeout=4)
        if not self.remote_mode and self.transcribe_queue is not None:
            self._put_sentinel(self.transcribe_queue)
        if self.stt_supervisor is not None:
            # Une finale rattrapée par Whisper peut avoir ses poids à charger.
            self.stt_supervisor.join(timeout=8)
        if self.remote_thread is not None:
            self.remote_thread.join(timeout=2)
        # Tout ce qui a été dit est là, le micro est éteint : c'est le moment de
        # demander, et de ne clore la réunion qu'ensuite. Close avant l'arrêt
        # des threads, la dernière phrase en ouvrait une nouvelle à elle seule.
        self._settle_pending(closing=True)
        self._persist_early_gestures()
        from benji import meetings

        meetings.end_current_meeting()
        # Après les joins : les compteurs (segments, drops) sont figés, on
        # persiste l'instantané final plutôt qu'un état encore en mouvement.
        if self.stats is not None:
            self.stats.save()
