"""Composition root de Benji : câble configs → pipeline → threads → UI.

`main.py` reste un point d'entrée mince ; toute l'orchestration du démarrage et
de l'arrêt vit ici, découpée en phases lisibles et pilotables. Chaque phase est
une méthode : on peut en stubber une poignée (Qt, audio, chargement du modèle)
pour tester la composition sans lancer réellement l'app.

IMPORTANT macOS : la politique « accessory » doit être posée AVANT `QApplication`
(cf. main.py) — ce module suppose que c'est déjà fait au moment où `run()` crée
le `QApplication`.
"""

from __future__ import annotations

import logging
import sys
import threading
from dataclasses import dataclass, field
from queue import Queue

from PySide6.QtGui import QShortcut
from PySide6.QtWidgets import QApplication

from benji.app_actions import UserActionsMixin
from benji.app_shortcuts import ShortcutsMixin
from benji.app_shutdown import ShutdownMixin
from benji.audio.capture import AudioCapture
from benji.audio.vad import VADProcessor
from benji.config import (
    IS_MACOS,
    AudioConfig,
    LLMConfig,
    STTConfig,
    UIConfig,
    VADConfig,
    ensure_secure_backend_url,
)
from benji.launch_mode import launch_mode
from benji.llm.providers import build_summary_provider
from benji.llm.summary_worker import SummaryWorker
from benji.queues import NotifyingQueue
from benji.stats import SessionStats
from benji.stt.transcriber import Transcriber
from benji.ui.display_bus import DisplayBus
from benji.ui.history_window import HistoryWindow
from benji.ui.live_summary_window import LiveSummaryWindow
from benji.ui.main_window import MainWindow
from benji.ui.overlay import SubtitleOverlay
from benji.ui.splash import SplashWindow
from benji.ui.tray import build_tray
from benji.ui.window_controller import WindowController

log = logging.getLogger(__name__)


@dataclass
class AppConfigs:
    """Les cinq dataclasses de config, regroupées pour l'injection/les tests."""

    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VADConfig = field(default_factory=VADConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)


class BenjiApplication(UserActionsMixin, ShortcutsMixin, ShutdownMixin):
    """État + orchestration du cycle de vie de l'app (démarrage → exec → arrêt)."""

    def __init__(self, configs: AppConfigs | None = None):
        self.cfg = configs or AppConfigs()

        # Renseignés au fil des phases de run().
        self.user_settings = None
        self.session = None
        self.stats: SessionStats | None = None
        self.session_start = None

        self.audio_queue: Queue | None = None
        self.transcribe_queue: Queue | None = None
        self.display_queue: Queue | None = None
        self.capture: AudioCapture | None = None
        self.vad: VADProcessor | None = None
        self.system_capture = None
        self.mixer = None

        self.app: QApplication | None = None
        self.remote_mode = False

        self.transcriber: Transcriber | None = None
        self.remote_stt = None
        self.history = None
        # Portillon de conservation (benji/recording.py), local **et** remote :
        # écouter n'est pas garder, quel que soit le moteur qui transcrit.
        self.consent = None

        self.vad_thread: threading.Thread | None = None
        self.stt_supervisor: threading.Thread | None = None
        self.remote_thread: threading.Thread | None = None
        self.stt_stopping = threading.Event()

        self.bus: DisplayBus | None = None
        self.overlay: SubtitleOverlay | None = None
        self.history_window: HistoryWindow | None = None
        self.live_summary_window: LiveSummaryWindow | None = None

        self.mode = "overlay"
        self.main_window: MainWindow | None = None
        self.controller: WindowController | None = None
        self.summary_worker: SummaryWorker | None = None
        self.live_summarizer = None
        self.meeting_titler = None
        self.tray = None
        self._shortcuts: list[QShortcut] = []  # garder les refs (sinon GC)
        self.global_hotkeys = None

        # Moments marqués avant l'accord de conservation, en mode sous-titres.
        self._pending_marks: list = []
        # Faux sur SIGTERM : plus personne n'est là pour répondre.
        self._ask_before_losing = True
        self._in_main_loop = False

    # --- orchestration ---

    def run(self) -> int:
        """Démarre l'app, entre dans la boucle Qt, puis arrête proprement."""
        self._build_configs()
        self._build_account()
        self._create_qapp()

        if not self._run_onboarding():
            # L'utilisateur a fermé l'assistant : démarrer quand même donnerait
            # une app sans micro ni modèle, qui ne transcrit rien et n'explique
            # pas pourquoi. On sort avant d'ouvrir quoi que ce soit.
            log.info("Premier lancement abandonné — arrêt.")
            return 0
        # Le pipeline se construit **après** l'assistant : c'est lui qui décide
        # local ou cloud. Construit avant, un « cloud Benji » choisi au premier
        # lancement ne valait qu'au suivant — et celui-ci chargeait Parakeet,
        # c'est-à-dire téléchargeait 2,3 Go que l'utilisateur venait de refuser.
        self._build_pipeline()

        splash = self._show_splash()
        try:
            self._load_transcriber(splash)
        except Exception:
            splash.close()
            raise
        self._start_stt()
        if self.mixer is not None:
            self.mixer.start()
        self.capture.start()
        splash.close()

        self._install_excepthooks()
        self._build_display()
        self._build_windows()
        self._build_tray_and_shortcuts()
        self._install_signal_handlers()

        log.info("Ctrl+Shift+H: history · Ctrl+Shift+S: live summary")
        self._in_main_loop = True
        exit_code = self.app.exec()
        self._in_main_loop = False

        self.shutdown()
        return exit_code

    # --- phases ---

    def _build_configs(self) -> None:
        # Préférences persistées (QSettings) : appliquées AVANT le chargement du
        # modèle pour que langue/taille de modèle prennent effet.
        from benji.settings import UserSettings

        self.user_settings = UserSettings()
        self.user_settings.hydrate(
            stt=self.cfg.stt, ui=self.cfg.ui, llm=self.cfg.llm, audio=self.cfg.audio
        )
        # Point de passage unique : session, providers, STT distant et billing
        # lisent tous cfg.llm.backend_url — valider ici couvre tout le monde.
        ensure_secure_backend_url(self.cfg.llm.backend_url)

    def _build_account(self) -> None:
        # Compte Benji : si une session est enregistrée, on injecte son access
        # token pour les appels backend. L'abonnement suit le compte, pas le poste.
        from benji.account import build_session

        self.session = build_session(self.cfg.llm.backend_url)
        token = self.session.access_token()
        if token:
            self.cfg.llm.backend_token = token

    def _build_pipeline(self) -> None:
        # Calculé ici (et pas dans _create_qapp) : le choix local/remote pilote
        # la construction du pipeline, avant même la création du QApplication.
        self.remote_mode = self.cfg.stt.stt_provider == "remote"

        self.stats = SessionStats()
        self.session_start = self.stats.session_start

        self.audio_queue = Queue(maxsize=100)
        self.transcribe_queue = Queue(maxsize=3)
        # Prévient le bus d'affichage au lieu d'être sondée (cf. benji/queues.py).
        self.display_queue = NotifyingQueue(maxsize=10)

        # Audio système : le micro alimente le mixeur, qui publie le mélange
        # dans audio_queue. Désactivé (ou boucle indisponible), le micro écrit
        # directement dans audio_queue — chemin historique, inchangé.
        capture_sink = self.audio_queue
        if self.cfg.audio.system_audio:
            self._build_system_audio()
            if self.mixer is not None:
                capture_sink = self.mixer.mic_queue

        self.capture = AudioCapture(capture_sink, self.cfg.audio, stats=self.stats)
        if not self.remote_mode:
            # En mode remote le VAD n'est jamais démarré : inutile de charger
            # le modèle Silero ONNX (fait dans VADProcessor.__init__).
            self.vad = VADProcessor(
                self.audio_queue, self.transcribe_queue, self.cfg.audio, self.cfg.vad,
                self.display_queue, stats=self.stats,
            )
        log.info("Starting...")

    def _build_system_audio(self) -> None:
        """Arme la capture système + le mixeur, ou renonce proprement.

        Toute défaillance (pilote absent, périphérique refusé) est non fatale :
        Benji retombe sur le micro seul. Un pilote de boucle est installé par
        l'utilisateur, il peut disparaître d'une session à l'autre — ça ne doit
        jamais empêcher l'app de démarrer.
        """
        from benji.audio.system_capture import AudioMixer, open_process_tap

        # Un périphérique choisi à la main dans les Préférences prime sur la
        # capture directe ; sinon celle-ci évite d'avoir à installer un pilote.
        system = None
        if not self.cfg.audio.system_audio_device:
            system = open_process_tap(self.cfg.audio.sample_rate)
        if system is None:
            system = self._open_loopback()
        if system is None:
            return

        self.system_capture = system
        self.mixer = AudioMixer(
            mic_queue=Queue(maxsize=100),
            audio_queue=self.audio_queue,
            system=system,
            system_gain=self.cfg.audio.system_audio_gain,
            stats=self.stats,
        )

    def _open_loopback(self):
        """Capture via un pilote de boucle (BlackHole…), ou None."""
        from benji.audio.loopback import select_loopback
        from benji.audio.system_capture import SystemAudioCapture

        try:
            import sounddevice as sd

            devices = list(sd.query_devices())
        except Exception as e:  # noqa: BLE001 — PortAudio
            log.warning("Audio système : énumération des périphériques impossible (%s)", e)
            return None

        device = select_loopback(devices, self.cfg.audio.system_audio_device)
        if device is None:
            log.warning(
                "Audio système activé mais aucun périphérique de boucle trouvé — "
                "micro seul. Installer BlackHole puis router la sortie."
            )
            return None

        system = SystemAudioCapture(device.name, sample_rate=self.cfg.audio.sample_rate)
        return system if system.start() else None

    def _create_qapp(self) -> None:
        self.app = QApplication(sys.argv)
        self.app.setApplicationName("Benji")
        # Par défaut, Qt quitte quand la dernière fenêtre se ferme. En mode
        # sous-titres, l'overlay ne compte pas comme une fenêtre : refermer
        # Réunions ou les Préférences éteignait Benji en pleine réunion.
        self.app.setQuitOnLastWindowClosed(False)

    def _run_onboarding(self) -> bool:
        """Assistant de premier lancement. False = l'utilisateur a renoncé.

        Placé **après** `_create_qapp` (il faut Qt) et **avant** le splash : il
        télécharge les poids que le splash attendrait sinon en silence, et pose
        l'autorisation micro avant que la capture ne l'exige.

        Le mode remote n'a ni modèle local ni assistant à montrer : la
        transcription se fait côté backend.
        """
        if not self._onboarding_required():
            return True
        from PySide6.QtWidgets import QDialog

        from benji.ui.onboarding_window import OnboardingWindow

        accepted = OnboardingWindow(session=self.session).exec() == QDialog.DialogCode.Accepted
        if accepted:
            # Le choix local/cloud vient d'être écrit dans les préférences : il
            # vaut pour ce lancement-ci, pas seulement le suivant.
            self.user_settings.hydrate(
                stt=self.cfg.stt, ui=self.cfg.ui, llm=self.cfg.llm, audio=self.cfg.audio
            )
        return accepted

    def _onboarding_required(self) -> bool:
        """Premier lancement — ou moteur local absent et jamais accepté.

        Le second cas est celui qui téléchargeait en douce : un assistant
        terminé sans télécharger, ou un passage du cloud au local dans les
        Préférences. Plutôt que d'aller chercher 2 Go sans rien dire, on
        repose la question.
        """
        from benji import onboarding

        if self.remote_mode or self.cfg.stt.stt_provider == "remote":
            return False
        if onboarding.needs_onboarding():
            return True
        return bool(onboarding.missing_models()) and not onboarding.local_models_allowed()

    def _show_splash(self) -> SplashWindow:
        # Charge le modèle sur un thread de fond pour que l'UI reste réactive et
        # que l'utilisateur voie une progression au lieu d'un process figé.
        splash = SplashWindow()
        splash.set_status(self._loading_message())
        splash.show()
        self.app.processEvents()
        return splash

    def _loading_message(self) -> str:
        if self.remote_mode:
            return "Connexion au service de transcription…"
        return "Chargement du modèle Parakeet…"

    def _load_transcriber(self, splash: SplashWindow) -> None:
        """Charge le modèle **sur le thread principal**. Ce n'est pas un détail.

        MLX lie les tableaux au stream du thread qui les évalue en premier. Chargé
        depuis un thread de fond éphémère — ce que faisait Benji du temps de
        Whisper, pour ne pas figer le splash — Parakeet devient définitivement
        inutilisable dès la mort de ce thread : chaque inférence lève « There is
        no Stream(gpu, N) in current thread », depuis n'importe quel thread, et
        aucun `mx.new_stream()` ne le répare.

        Le prix est un blocage de l'UI pendant le chargement, mesuré à ~0,7 s
        depuis le cache disque.
        """
        if self.remote_mode:
            # Transcription côté backend : pas de modèle local, pas de VAD. Le micro
            # est streamé au backend, dont les events alimentent display_queue.
            from benji.history import TranscriptionHistory
            from benji.recording import RecordingConsent
            from benji.stt.remote import build_remote_stt_client

            self.history = TranscriptionHistory()
            # Le client distant écrivait droit dans l'historique : en mode cloud,
            # tout partait sur disque sans l'accord que le mode local exige. Il
            # écrit désormais à travers le même portillon (même signature `add`).
            self.consent = RecordingConsent(
                self.history, armed=not self.cfg.stt.confirm_before_saving
            )
            self.remote_stt = build_remote_stt_client(
                self.audio_queue, self.display_queue, self.consent,
                self.cfg.stt, self.cfg.llm, sample_rate=self.cfg.audio.sample_rate,
                # Rafraîchi à chaque (re)connexion : l'access token expire en 15 min.
                token_provider=self.session.access_token if self.session else None,
            )
            splash.set_status("Démarrage de la capture audio…")
            self.app.processEvents()
            return

        self.transcriber = Transcriber(
            self.transcribe_queue, self.display_queue, self.cfg.stt,
            stats=self.stats, sample_rate=self.cfg.audio.sample_rate,
        )
        splash.set_status("Préchauffage du modèle…")
        self.app.processEvents()
        self.transcriber.warmup()
        self.history = self.transcriber.history
        self.consent = getattr(self.transcriber, "consent", None)

        splash.set_status("Démarrage de la capture audio…")
        self.app.processEvents()

    def _start_stt(self) -> None:
        if self.remote_mode:
            self.remote_thread = threading.Thread(
                target=self.remote_stt.run, daemon=True, name="RemoteSTT"
            )
            self.remote_thread.start()
            return

        self.vad_thread = threading.Thread(target=self.vad.run, daemon=True, name="VAD")
        self.stt_supervisor = threading.Thread(
            target=self._stt_supervisor_loop, daemon=True, name="STT-supervisor"
        )
        self.vad_thread.start()
        self.stt_supervisor.start()

    def _stt_supervisor_loop(self) -> None:
        # Supervisor: restart the STT thread if it dies. The transcriber's run loop
        # already catches per-segment errors; this is the last-resort safety net for
        # anything that escapes (e.g. backend crash, OOM in a tokenizer).
        backoff = 1.0
        while not self.stt_stopping.is_set():
            t = threading.Thread(target=self.transcriber.run, daemon=True, name="STT")
            t.start()
            t.join()
            if self.stt_stopping.is_set():
                return
            log.error("STT thread exited unexpectedly; restarting in %.1fs", backoff)
            if self.stats is not None:
                self.stats.record_drop("stt_thread_restart")
            self.stt_stopping.wait(timeout=backoff)
            backoff = min(backoff * 2, 30.0)

    def _install_excepthooks(self) -> None:
        def qt_exception_hook(exc_type, exc_value, exc_traceback):
            if not issubclass(exc_type, KeyboardInterrupt):
                log.error("Uncaught exception: %s: %s", exc_type.__name__, exc_value)
            sys.__excepthook__(exc_type, exc_value, exc_traceback)

        def unraisable_hook(unraisable):
            log.error(
                "Unraisable exception: %s: %s",
                unraisable.exc_type.__name__,
                unraisable.exc_value,
            )

        sys.excepthook = qt_exception_hook
        sys.unraisablehook = unraisable_hook

    def _build_display(self) -> None:
        self.bus = DisplayBus(self.display_queue)
        self.bus.start()

        # Mode de lancement : CLI overlay-seul vs .app fenêtre principale.
        self.mode = launch_mode()
        self.overlay = SubtitleOverlay(
            self.bus, self.cfg.ui, interactive=(self.mode == "window")
        )
        log.info("Launch mode: %s", self.mode)

    def _open_preferences(self) -> None:
        from benji.ui.preferences_dialog import PreferencesDialog

        PreferencesDialog(
            self.cfg.stt, self.cfg.ui, self.user_settings,
            on_live_change=self.overlay.apply_config,
            llm_config=self.cfg.llm,
            audio_config=self.cfg.audio,
        ).exec()

    def _build_windows(self) -> None:
        # Un seul provider de résumé pour toute l'app : la fenêtre Réunions
        # appelait le modèle local d'office, cloud choisi ou non. Le jeton est
        # redemandé à la session à chaque résumé (il expire en 15 min).
        summary_provider = build_summary_provider(
            self.cfg.llm,
            token_provider=self.session.access_token if self.session else None,
        )
        self.history_window = HistoryWindow(
            session_start=self.session_start, stats=self.stats,
            summary_provider=summary_provider,
            before_new_meeting=self._settle_pending,
        )
        self.history_window.hide()

        self.live_summary_window = LiveSummaryWindow()
        self.live_summary_window.hide()
        self.history_window.speaker_named.connect(self._on_speaker_named_in_history)
        # Nouvelle réunion (ou réunion en cours effacée) depuis la fenêtre
        # Réunions : même conséquence que depuis le tray.
        self.history_window.current_meeting_changed.connect(self._on_new_meeting)

        if self.mode != "window":
            self.bus.event.connect(self._on_display_event)
            return

        self.summary_worker = SummaryWorker(provider=summary_provider)
        self.summary_worker.start()

        self.main_window = MainWindow(
            bus=self.bus,
            history=self.history,
            session_start=self.session_start,
            summary_worker=self.summary_worker,
            on_minimize=lambda: self.controller.show_overlay() if self.controller else None,
            on_open_preferences=self._open_preferences,
            on_toggle_pause=self.toggle_pause,
            on_save_meeting=self._save_meeting if self._consent is not None else None,
            on_learn_term=self._learn_term if self.transcriber is not None else None,
            session=self.session,
            backend_url=self.cfg.llm.backend_url,
        )
        self.controller = WindowController(
            main_window=self.main_window,
            overlay=self.overlay,
            initial_mode="window",
        )
        # Click sur overlay → revient à la fenêtre.
        self.overlay._on_click = lambda: self.controller.show_window()
        # Un locuteur nommé dans le Live l'est aussi dans les sous-titres.
        self.main_window.live_tab.speaker_named.connect(self.overlay.set_speaker_name)
        # Après la MainWindow : la ligne est déjà au Live quand on la nomme.
        self.bus.event.connect(self._on_display_event)

    def _build_tray_and_shortcuts(self) -> None:
        show_main = (lambda: self.controller.show_window()) if self.controller else None
        self.tray = build_tray(
            self.history_window, self.live_summary_window,
            show_main_window=show_main, session=self.session,
            backend_url=self.cfg.llm.backend_url, open_preferences=self._open_preferences,
            toggle_pause=self.toggle_pause,
            is_paused=lambda: self.capture.is_paused,
            stats=self.stats,
            stt_config=self.cfg.stt,
            mark_moment=self._mark_moment,
            save_meeting=self._save_meeting if self._has_consent_gate else None,
            is_saving=self._is_saving,
            on_new_meeting=self._on_new_meeting,
            before_new_meeting=self._settle_pending,
        )

        # Optional: rolling live summary.
        if self.cfg.stt.live_summary_interval_s > 0:
            from benji.llm.live_summary import LiveSummarizer

            self.live_summarizer = LiveSummarizer(
                interval_seconds=self.cfg.stt.live_summary_interval_s,
                session_start=self.session_start,
                on_summary=self.live_summary_window.on_summary,
                on_summary_start=self.live_summary_window.on_summary_start,
                on_summary_chunk=self.live_summary_window.on_summary_chunk,
            )
            self.live_summarizer.start()

        # Titre automatique de la réunion : le modèle local est déjà chargé pour
        # la correction et le résumé, et « Réunion du 21/08 à 14:32 » ne dit rien
        # de ce qu'on trouvera dedans. En mode remote, aucun modèle local n'est
        # chargé — on n'en réveillerait un que pour ça.
        if self.cfg.stt.auto_title and not self.remote_mode:
            from benji.llm.titler import MeetingTitler

            self.meeting_titler = MeetingTitler(
                on_renamed=self.history_window.meeting_renamed.emit
            )
            self.meeting_titler.start()

        self._install_global_hotkeys()

        self._add_shortcut("Ctrl+Shift+H", lambda: self._toggle(self.history_window))
        self._add_shortcut("Ctrl+Shift+S", lambda: self._toggle(self.live_summary_window))
        if IS_MACOS:
            # Diagnostic: dump current macOS window state on demand.
            self._add_shortcut(
                "Ctrl+Shift+D",
                lambda: self.overlay._apply_macos_window_settings(verbose=True),
            )
