"""Les gestes de l'utilisateur sur la réunion en cours, d'où qu'ils viennent.

Pause du micro, accord de conservation, moment marqué, nouvelle réunion,
nommage d'un locuteur, terme appris : chacun peut partir de la fenêtre, du
tray, d'un raccourci global ou du bus d'affichage. C'est ici que l'état est
**unifié** — sinon accorder depuis le menu laisserait le bandeau de la fenêtre
affirmer le contraire.

Mixin de `BenjiApplication` (cf. `benji/app.py`) : il lit l'état que les phases
de démarrage y ont posé (`capture`, `vad`, `display_queue`, `transcriber`,
`consent`, `overlay`, `main_window`, `cfg`) et n'en crée aucun.
"""

from __future__ import annotations

import contextlib
import logging
from queue import Full

from benji import clock
from benji.speaker_intro import detect_self_name

log = logging.getLogger(__name__)

# En deçà, il n'y a pas de réunion à perdre : quelques mots captés en ouvrant
# Benji pour changer un réglage ne valent pas une question à la fermeture.
_MIN_CHARS_TO_ASK = 80


class UserActionsMixin:
    @property
    def _gate(self):
        """Le portillon de conservation, local ou remote. None s'il n'y en a pas."""
        if self.consent is not None:
            return self.consent
        return getattr(getattr(self, "transcriber", None), "consent", None)

    @property
    def _consent(self):
        """Portillon de conservation encore fermé, s'il y en a un.

        None quand l'accord est déjà donné — ou d'office, avec
        `confirm_before_saving` désactivé : rien n'est alors à demander.
        """
        consent = self._gate
        if consent is None or consent.armed:
            return None
        return consent

    def _mark_moment(self) -> bool:
        """Marque le moment présent. Faux si rien n'a encore été transcrit.

        Passe par la fenêtre quand elle existe (la marque doit *se voir* sur la
        ligne de temps), sinon écrit directement dans le registre — l'overlay
        seul reste un mode d'usage complet.
        """
        if self.main_window is not None:
            return self.main_window.live_tab.mark_moment()
        from benji import meetings

        at = clock.now()
        if meetings.add_mark(at) is not None:
            return True
        # Des phrases attendent l'accord : la marque attend avec elles.
        gate = self._gate
        if gate is None or not gate.pending_count:
            return False
        self._pending_marks.append(at)
        return True

    def _learn_term(self, term: str) -> bool:
        """Apprend un terme du glossaire et l'arme sur le moteur en cours."""
        if self.transcriber is None:
            return False
        return self.transcriber.learn_term(term)

    @property
    def _has_consent_gate(self) -> bool:
        return self._gate is not None

    def _is_saving(self) -> bool:
        consent = self._gate
        return bool(consent.armed) if consent is not None else True

    def _on_speaker_named_in_history(self, meeting_id: str, label: str, name: str) -> None:
        """Un nom posé dans la fenêtre Réunions vaut pour le direct, si c'est
        la réunion en cours : sinon le Live et les sous-titres continueraient
        d'afficher « A » pour quelqu'un qu'on vient de nommer."""
        from benji import meetings

        if meeting_id != meetings.current_meeting_id():
            return
        if self.main_window is not None:
            self.main_window.live_tab.set_speaker_name(label, name)  # relaie à l'overlay
        elif self.overlay is not None:
            self.overlay.set_speaker_name(label, name)

    def _on_display_event(self, item) -> None:
        """Quelqu'un se présente : son étiquette devient son prénom.

        « Bonjour, je m'appelle Guillaume » nomme le locuteur de la phrase,
        comme un clic sur « A » l'aurait fait — Live, sous-titres et réunion.
        Un nom déjà posé n'est **jamais** remplacé : ni celui qu'on a tapé, ni
        un premier nom détecté (une réplique mal attribuée par la diarisation
        ne doit pas rebaptiser quelqu'un en pleine réunion).
        """
        if not isinstance(item, dict) or item.get("type") != "final_text":
            return
        if item.get("drop") or item.get("corrected"):
            return
        label = item.get("speaker")
        if not label or self.overlay is None or self.overlay.speaker_name(label):
            return
        name = detect_self_name(item.get("text", ""))
        if name is None:
            return
        # Ni le nom ni le texte dans le log : c'est du contenu de réunion.
        log.info("Locuteur nommé d'après sa présentation")
        if self.main_window is not None:
            self.main_window.live_tab.set_speaker_name(label, name)  # relaie à l'overlay
        else:
            self.overlay.set_speaker_name(label, name)
        # Écouter n'est pas garder : le nom ne va sur disque qu'avec l'accord.
        if self._is_saving():
            from benji import meetings

            try:
                meetings.name_speaker(label, name)
            except Exception:
                log.exception("Nom de locuteur non persisté")

    def _on_new_meeting(self) -> None:
        """Nouvelle réunion : l'accord est à redemander, le bandeau revient.

        Les noms de locuteurs repartent de zéro : « A » ne désigne plus
        forcément la même personne.
        """
        self._pending_marks.clear()
        if self.main_window is not None:
            self.main_window.live_tab.clear_speaker_names()
            self.main_window.live_tab.take_pending_marks()
        if self.overlay is not None:
            self.overlay.clear_speaker_names()
        consent = self._gate
        if consent is None:
            return
        consent.reset(armed=not self.cfg.stt.confirm_before_saving)
        if self.main_window is not None:
            self.main_window.live_tab.set_consent_pending(not consent.armed)

    def _save_meeting(self) -> int:
        """Accorde la conservation de la réunion en cours. Retourne le versé.

        Appelable depuis la fenêtre **ou** le tray : c'est ici que l'état est
        unifié, sinon accorder depuis le menu laisserait le bandeau de la
        fenêtre affirmer le contraire.
        """
        consent = self._consent
        versees = consent.arm() if consent is not None else 0
        self._persist_early_gestures()
        if self.main_window is not None:
            self.main_window.live_tab.set_consent_pending(False)
        return versees

    def _persist_early_gestures(self) -> None:
        """Verse les prénoms et les marques posés avant l'accord.

        On se présente et on nomme au **début** d'une réunion, donc souvent avant
        d'avoir cliqué « Enregistrer » : faute de réunion ouverte, ces gestes
        restaient à l'écran et n'atteignaient jamais le registre.
        """
        from benji import meetings

        if not self._is_saving() or meetings.current_meeting_id() is None:
            return
        marks, self._pending_marks = self._pending_marks, []
        if self.main_window is not None:
            marks += self.main_window.live_tab.take_pending_marks()
        try:
            for at in marks:
                meetings.add_mark(at)
            if self.overlay is not None:
                # L'overlay reçoit tous les noms, d'où qu'ils viennent.
                known = meetings.speaker_names()
                for label, name in self.overlay.speaker_names().items():
                    if known.get(label) != name:
                        meetings.name_speaker(label, name)
        except Exception:
            log.exception("Noms ou marques non persistés")

    def _settle_pending(self, *, closing: bool = False) -> None:
        """Demande s'il faut garder ce qui attend, avant que ce soit perdu.

        Appelé à la fermeture et avant une nouvelle réunion, les deux seuls
        moments où l'attente disparaît. Sans réponse, rien n'est écrit.
        """
        consent = self._consent
        span = consent.pending_span() if consent is not None else None
        if span is None or span[1] < _MIN_CHARS_TO_ASK or not self._ask_before_losing:
            return
        from benji.ui.keep_dialog import ask_keep

        count, _, since = span
        if ask_keep(count, since, closing=closing):
            self._save_meeting()
        else:
            log.info("Conservation refusée — %d entrée(s) abandonnée(s)", count)

    def toggle_pause(self) -> bool:
        """Bascule la pause micro. Retourne le nouvel état (True = en pause).

        La pause ferme réellement le stream d'entrée (l'indicateur micro macOS
        s'éteint). Appelé depuis le tray et la fenêtre principale — thread Qt.

        La capture système suit le micro : mettre en pause doit tout arrêter,
        sinon le voyant micro éteint laisserait croire que plus rien n'est
        transcrit alors que la réunion continuerait de l'être.
        """
        if self.capture.is_paused:
            self.capture.resume()
            if self.system_capture is not None:
                self.system_capture.start()
        else:
            self.capture.pause()
            if self.system_capture is not None:
                self.system_capture.stop()
            # L'énoncé en cours ne se terminera pas de lui-même : le VAD le clôt
            # (sinon, à la reprise, la phrase suivante lui était recollée —
            # parfois des minutes plus tard).
            if self.vad is not None:
                self.vad.request_flush()
            # Éteindre l'indicateur « en écoute » de l'UI. **Sans bloquer** : on
            # est sur le thread Qt, celui-là même qui vide display_queue — un
            # `put` bloquant sur une file pleine figeait l'app pour de bon.
            if self.display_queue is not None:
                with contextlib.suppress(Full):
                    self.display_queue.put_nowait({"type": "vad_status", "speaking": False})
        paused = self.capture.is_paused
        if self.main_window is not None:
            self.main_window.set_paused(paused)
        return paused
