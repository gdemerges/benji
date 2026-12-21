"""Quitter Benji ne perd rien — ou demande avant.

La chaîne d'arrêt est exercée avec ses **vrais fils** (VAD, superviseur, STT) ;
seuls les modèles sont simulés. C'est l'ordre des sentinelles qui est en jeu, et
il ne se voit pas en appelant les étages un par un.
"""

from __future__ import annotations

import signal
import threading
from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

import benji.stt.transcriber as transcriber_mod
from benji import meetings
from benji.app import AppConfigs, BenjiApplication
from benji.audio.vad import VADProcessor
from benji.config import AudioConfig, STTConfig, VADConfig
from benji.history import TranscriptionHistory
from benji.queues import NotifyingQueue
from benji.ui import keep_dialog

LONGUE = "On valide le budget du trimestre et on se revoit mardi pour trancher la question du planning."


class _Engine:
    """Un décodage = la phrase suivante, avec le délai d'un vrai moteur."""

    name = "fake"

    def __init__(self, sentences):
        self._sentences = iter(sentences)

    def transcribe(self, audio):
        threading.Event().wait(0.05)
        for i, word in enumerate(next(self._sentences).split()):
            yield {"text": word, "start": i * 0.1, "end": i * 0.1 + 0.1}


@pytest.fixture
def running(monkeypatch):
    """Une app dont le pipeline tourne, en pleine phrase."""

    def start(*sentences, confirm=True) -> BenjiApplication:
        engine = _Engine(sentences)
        monkeypatch.setattr(transcriber_mod, "build_backend", lambda *a, **k: engine)
        monkeypatch.setattr(transcriber_mod, "build_final_backend", lambda *a, **k: None)
        app = BenjiApplication(AppConfigs(
            stt=STTConfig(diarization=False, confirm_before_saving=confirm)))
        app.audio_queue, app.transcribe_queue = Queue(maxsize=100), Queue(maxsize=3)
        app.display_queue = NotifyingQueue(maxsize=10)
        with patch("benji.audio.vad._download_model", return_value="/dev/null"), \
             patch("benji.audio.vad.SileroVADOnnx") as model:
            model.return_value.side_effect = lambda *a, **k: 0.9  # ne se tait jamais
            app.vad = VADProcessor(
                app.audio_queue, app.transcribe_queue, AudioConfig(),
                VADConfig(partial_interval_ms=0), app.display_queue)
        app.transcriber = transcriber_mod.Transcriber(
            app.transcribe_queue, app.display_queue, app.cfg.stt)
        app.consent = app.transcriber.consent
        app._start_stt()
        for _ in range(30):
            app.audio_queue.put(np.zeros(512, dtype=np.float32))
        return app

    return start


@pytest.fixture
def asked(monkeypatch):
    """Répond à la question, et note ce qui a été demandé."""
    calls = []

    def answer(value: bool) -> list:
        monkeypatch.setattr(keep_dialog, "ask_keep",
                            lambda n, since, closing: calls.append((n, closing)) or value)
        return calls

    return answer


def _texts() -> list[str]:
    return [e["text"] for e in TranscriptionHistory()._iter_entries()]


def test_le_sentinelle_darret_ne_bloque_pas_sur_une_file_pleine():
    q = Queue(maxsize=1)
    q.put("x")
    BenjiApplication._put_sentinel(q)  # doit rendre la main au lieu de bloquer
    assert q.qsize() == 1


def test_la_phrase_en_cours_est_gardee_dans_sa_reunion(running):
    """Deux pertes d'un coup : la phrase non close mourait dans le VAD ; et la
    réunion, close trop tôt, en laissait une seconde s'ouvrir pour elle seule."""
    app = running("Dernière phrase dite en quittant.", confirm=False)
    app.history = app.transcriber.history
    app.history.add("Première.")
    reunion = meetings.current_meeting_id()

    app.shutdown()

    assert _texts() == ["Première.", "Dernière phrase dite en quittant."]
    (meeting,) = meetings.store().list()
    assert meeting.id == reunion and meeting.ended_at is not None


def test_fermer_demande_avant_de_perdre_et_garde_sur_accord(running, asked):
    calls = asked(True)
    app = running(LONGUE)

    app.shutdown()

    assert calls == [(1, True)]  # la phrase en cours est comptée
    assert _texts() == [LONGUE]
    (meeting,) = meetings.store().list()
    assert meeting.ended_at is not None


def test_sans_accord_rien_n_est_ecrit(running, asked):
    calls = asked(False)
    app = running(LONGUE)
    app.shutdown()
    assert calls == [(1, True)]
    assert _texts() == [] and meetings.store().list() == []


def test_quelques_mots_ne_valent_pas_une_question(running, asked):
    calls = asked(True)
    app = running("Allô ?")
    app.shutdown()
    assert calls == [] and _texts() == []


def test_sigterm_ne_pose_pas_de_question(running, asked, qapp):
    calls = asked(True)
    app = running(LONGUE)
    app.app, app.overlay = qapp, SimpleNamespace(cleanup=lambda: None, speaker_names=dict)
    app._handle_signal(signal.SIGTERM, None)
    app.shutdown()
    assert calls == [] and _texts() == []


def test_noms_et_marques_poses_avant_l_accord_sont_verses():
    """On se présente au début d'une réunion, donc souvent avant d'enregistrer."""
    app = BenjiApplication()
    from benji.recording import RecordingConsent

    app.consent = RecordingConsent(TranscriptionHistory())
    app.overlay = SimpleNamespace(speaker_names=lambda: {"A": "Marie"},
                                  clear_speaker_names=lambda: None)
    assert app._mark_moment() is False  # rien de dit, rien à marquer
    app.consent.add("Je suis chargée du budget.", "A")
    assert app._mark_moment() is True
    assert meetings.store().list() == []  # écouter n'est pas garder

    app._save_meeting()

    assert meetings.speaker_names() == {"A": "Marie"}
    assert len(meetings.marks()) == 1


def test_nouvelle_reunion_garde_la_precedente_sur_accord(asked):
    from benji.recording import RecordingConsent

    calls = asked(True)
    app = BenjiApplication()
    app.consent = RecordingConsent(TranscriptionHistory())
    app.consent.add(LONGUE)

    app._settle_pending()  # l'ordre du tray et de la fenêtre Réunions
    nouvelle = meetings.start_meeting()
    app._on_new_meeting()

    assert calls == [(1, False)]
    assert nouvelle.id not in TranscriptionHistory().group_by_meeting()
    assert _texts() == [LONGUE]
    assert not app.consent.armed  # l'accord ne se reporte pas


def test_la_question_ne_se_ferme_pas_sur_echap(qtbot):
    """Une réunion ne se perd pas sur une touche de trop."""
    from datetime import datetime

    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    seen = []

    def drive():
        box = next(w for w in QApplication.topLevelWidgets()
                   if isinstance(w, QMessageBox) and w.isVisible())
        qtbot.keyClick(box, Qt.Key.Key_Escape)
        seen.append(box.isVisible())
        assert "42 phrases" in box.informativeText() and "14:03" in box.informativeText()
        box.defaultButton().click()

    QTimer.singleShot(50, drive)
    assert keep_dialog.ask_keep(42, datetime(2026, 9, 26, 14, 3), closing=True) is True
    assert seen == [True]


def test_fermer_une_fenetre_secondaire_ne_quitte_pas(qapp):
    """En mode sous-titres, refermer Réunions éteignait Benji."""
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QWidget

    app = BenjiApplication()
    with patch("benji.app.QApplication", return_value=qapp):
        app._create_qapp()
    w = QWidget()
    w.show()
    QTimer.singleShot(0, w.close)
    QTimer.singleShot(200, lambda: qapp.exit(7))
    assert qapp.exec() == 7
