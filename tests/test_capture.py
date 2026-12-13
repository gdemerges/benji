"""AudioCapture : le callback CoreAudio ne doit jamais bloquer (queue pleine → drop)."""

from queue import Queue

import numpy as np

from benji.audio.capture import AudioCapture
from benji.stats import SessionStats


def _chunk() -> np.ndarray:
    # Le callback reçoit du (frames, channels) ; on ne garde que le canal 0.
    return np.zeros((4, 1), dtype=np.float32)


def test_callback_drops_when_queue_full():
    stats = SessionStats()
    capture = AudioCapture(Queue(maxsize=1), stats=stats)

    capture._callback(_chunk(), 4, None, None)  # remplit la queue
    capture._callback(_chunk(), 4, None, None)  # queue pleine → drop, pas de blocage

    assert capture.audio_queue.qsize() == 1
    assert stats.snapshot()["drops"] == {"audio_queue_full": 1}


def test_callback_without_stats_still_drops_silently():
    capture = AudioCapture(Queue(maxsize=1))
    capture._callback(_chunk(), 4, None, None)
    capture._callback(_chunk(), 4, None, None)  # ne doit pas lever
    assert capture.audio_queue.qsize() == 1


def test_pause_closes_stream_and_resume_reopens(monkeypatch):
    """pause() ferme le stream (indicateur micro macOS éteint) ; resume() le rouvre."""
    capture = AudioCapture(Queue())
    opened: list[bool] = []
    monkeypatch.setattr(capture, "_open_stream", lambda: opened.append(True) or True)
    closed: list[bool] = []
    monkeypatch.setattr(capture, "_close_stream", lambda: closed.append(True))

    assert not capture.is_paused
    capture.pause()
    assert capture.is_paused
    assert closed == [True]

    capture.pause()  # idempotent : pas de double fermeture
    assert closed == [True]

    capture.resume()
    assert not capture.is_paused
    assert opened == [True]

    capture.resume()  # idempotent : pas de double ouverture
    assert opened == [True]


# --- ouverture du flux et reconnexion -----------------------------------------

import pytest  # noqa: E402

import benji.audio.capture as capture_mod  # noqa: E402


class FakeStream:
    def __init__(self, fail_start=False, **kwargs):
        self.kwargs = kwargs
        self.active = True
        self.started = self.stopped = self.closed = False
        if fail_start:
            raise OSError("périphérique introuvable")

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


class FakeSD:
    """Remplace sounddevice : `fail` = nombre d'ouvertures qui échoueront."""

    def __init__(self, fail=0):
        self.fail = fail
        self.streams: list[FakeStream] = []
        self.rescans = 0

    def InputStream(self, **kwargs):
        if self.fail:
            self.fail -= 1
            return FakeStream(fail_start=True)
        stream = FakeStream(**kwargs)
        self.streams.append(stream)
        return stream

    def query_devices(self, kind=None):
        return {"name": "Micro MacBook"}

    def _terminate(self):
        self.rescans += 1

    def _initialize(self):
        pass


@pytest.fixture
def sd(monkeypatch):
    fake = FakeSD()
    monkeypatch.setattr(capture_mod, "sd", fake)
    return fake


def test_ouverture_configure_le_flux_attendu_par_le_vad(sd):
    capture = AudioCapture(Queue())
    assert capture._open_stream() is True
    kwargs = sd.streams[0].kwargs
    # 512 échantillons à 16 kHz : contrainte du modèle Silero ONNX.
    assert kwargs["samplerate"] == 16000 and kwargs["blocksize"] == 512
    assert kwargs["callback"] == capture._callback
    assert sd.streams[0].started and capture.stream is sd.streams[0]


def test_echec_d_ouverture_ne_leve_pas(sd):
    sd.fail = 1
    capture = AudioCapture(Queue())
    assert capture._open_stream() is False
    assert capture.stream is None


def test_start_sans_micro_echoue_franchement(sd):
    sd.fail = 1
    with pytest.raises(RuntimeError):
        AudioCapture(Queue()).start()


def test_fermeture_tolere_un_flux_deja_mort(sd):
    capture = AudioCapture(Queue())
    capture._open_stream()

    def dead():
        raise OSError("PortAudio not initialized")

    capture.stream.stop = dead
    capture._close_stream()  # ne lève pas
    assert capture.stream is None


def _run_watchdog(capture, monkeypatch, sleeps_before_stop):
    """Joue la boucle du watchdog sans attendre, arrêtée après N attentes."""
    sleeps = []

    def fake_sleep(s):
        sleeps.append(s)
        if len(sleeps) >= sleeps_before_stop:
            capture._stop.set()

    monkeypatch.setattr(capture_mod.time, "sleep", fake_sleep)
    capture._watchdog_loop()
    return sleeps


def test_watchdog_reconnecte_un_micro_perdu_avec_backoff(sd, monkeypatch):
    capture = AudioCapture(Queue())
    capture._open_stream()
    lost = capture.stream
    lost.active = False  # micro débranché
    sd.fail = 3  # trois tentatives ratées avant que le périphérique revienne

    sleeps = _run_watchdog(capture, monkeypatch, sleeps_before_stop=5)

    assert lost.closed and sd.rescans == 1
    # réveil, trois échecs à délai doublé, reconnexion, réveil suivant.
    assert sleeps == [1.0, 0.5, 1.0, 2.0, 1.0]
    assert capture.stream is sd.streams[-1] and capture.stream.active


def test_watchdog_plafonne_le_backoff(sd, monkeypatch):
    capture = AudioCapture(Queue())
    capture._open_stream()
    capture.stream.active = False
    sd.fail = 6
    sleeps = _run_watchdog(capture, monkeypatch, sleeps_before_stop=8)
    assert sleeps[1:7] == [0.5, 1.0, 2.0, 4.0, 5.0, 5.0]


def test_watchdog_ne_rouvre_pas_pendant_une_pause(sd, monkeypatch):
    """La pause ferme le flux exprès (voyant micro éteint) : le rouvrir
    rallumerait l'écoute derrière le dos de l'utilisateur."""
    capture = AudioCapture(Queue())
    capture._open_stream()
    capture.pause()
    _run_watchdog(capture, monkeypatch, sleeps_before_stop=3)
    assert len(sd.streams) == 1 and capture.stream is None


def test_watchdog_laisse_tranquille_un_flux_actif(sd, monkeypatch):
    capture = AudioCapture(Queue())
    capture._open_stream()
    _run_watchdog(capture, monkeypatch, sleeps_before_stop=3)
    assert len(sd.streams) == 1 and sd.rescans == 0


def test_reprise_apres_pause_rouvre_un_flux(sd):
    capture = AudioCapture(Queue())
    capture._open_stream()
    capture.pause()
    capture.resume()
    assert len(sd.streams) == 2 and capture.stream is sd.streams[1]


def test_stop_ferme_le_flux(sd):
    capture = AudioCapture(Queue())
    capture._open_stream()
    stream = capture.stream
    capture.stop()
    assert stream.stopped and stream.closed and capture._stop.is_set()


def test_les_pertes_sont_logguees_avec_parcimonie(caplog):
    """Le callback tourne ~30 fois par seconde : un log par perte noierait
    le fichier joint aux rapports de bug."""
    capture = AudioCapture(Queue(maxsize=1))
    for _ in range(50):
        capture._callback(_chunk(), 4, None, None)
    assert caplog.text.count("audio_queue full") == 1
