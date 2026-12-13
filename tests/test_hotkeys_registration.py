"""Enregistrement et déclenchement des raccourcis globaux, bibliothèques simulées.

`test_hotkeys.py` couvre l'analyse des combinaisons et les replis. Ici on
remplace Carbon, user32 et Xlib par des doubles qui enregistrent les appels :
c'est le seul filet pour les chemins Windows et Linux, **jamais exécutés sur
une vraie machine** (cf. CLAUDE.md racine). On y vérifie ce qui ne se voit pas
à l'œil nu — identifiants, masques de verrouillage, désinscription, et qu'une
action en échec ne remonte jamais dans la bibliothèque système.
"""

import ctypes
import threading

import pytest

import benji.hotkeys.linux as linux_mod
import benji.hotkeys.macos as macos_mod
import benji.hotkeys.windows as windows_mod
from benji.hotkeys import GlobalHotkeys, parse_shortcut_windows, parse_shortcut_x11
from benji.hotkeys.linux import LinuxHotkeys
from benji.hotkeys.windows import WindowsHotkeys


def _boom():
    raise RuntimeError("action cassée")


# --- macOS : Carbon -----------------------------------------------------------


class FakeCarbon:
    def __init__(self, register_status=0, install_status=0):
        self.register_status = register_status
        self.install_status = install_status
        self.installs = 0
        self.registered: list[tuple[int, int, int]] = []
        self.unregistered: list = []
        self.pressed_id = 0

    def GetApplicationEventTarget(self):
        return 1

    def InstallEventHandler(self, target, handler, count, spec, user_data, out_ref):
        self.installs += 1
        return self.install_status

    def RegisterEventHotKey(self, key_code, modifiers, hotkey_id, target, options, ref):
        self.registered.append((key_code.value, modifiers.value, hotkey_id.id))
        return self.register_status

    def UnregisterEventHotKey(self, ref):
        self.unregistered.append(ref)

    def GetEventParameter(self, event, name, type_, actual_type, size, actual_size, out):
        out._obj.id = self.pressed_id  # `out` est un byref() vers _EventHotKeyID


@pytest.fixture
def carbon(monkeypatch):
    monkeypatch.setattr(macos_mod, "IS_MACOS", True)
    fake = FakeCarbon()
    hotkeys = GlobalHotkeys()
    hotkeys._carbon = fake  # _load() rend la bibliothèque déjà chargée
    return hotkeys, fake


def test_carbon_enregistre_avec_des_identifiants_distincts(carbon):
    hotkeys, fake = carbon
    assert hotkeys.register("Ctrl+Alt+Cmd+B", lambda: None)
    assert hotkeys.register("Ctrl+Alt+Cmd+M", lambda: None)
    key_b, mods = macos_mod.parse_shortcut("Ctrl+Alt+Cmd+B")
    assert fake.registered[0] == (key_b, mods, 1)
    assert [r[2] for r in fake.registered] == [1, 2]
    assert fake.installs == 1  # un seul gestionnaire pour tous les raccourcis


def test_carbon_refus_du_systeme_ne_consomme_pas_d_identifiant(carbon):
    hotkeys, fake = carbon
    fake.register_status = -9878  # eventHotKeyExistsErr : déjà pris ailleurs
    assert hotkeys.register("Ctrl+Alt+Cmd+B", lambda: None) is False
    assert hotkeys._callbacks == {} and hotkeys._next_id == 1


def test_carbon_gestionnaire_refuse_est_retente_au_raccourci_suivant(carbon):
    hotkeys, fake = carbon
    fake.install_status = -50
    assert hotkeys.register("Ctrl+Alt+Cmd+B", lambda: None) is False
    fake.install_status = 0
    assert hotkeys.register("Ctrl+Alt+Cmd+B", lambda: None) is True
    assert fake.installs == 2


def test_carbon_frappe_declenche_la_bonne_action(carbon):
    hotkeys, fake = carbon
    fired = []
    hotkeys.register("Ctrl+Alt+Cmd+B", lambda: fired.append("b"))
    hotkeys.register("Ctrl+Alt+Cmd+M", lambda: fired.append("m"))
    fake.pressed_id = 2
    assert hotkeys._dispatch(None, 0, None) == 0
    fake.pressed_id = 99  # identifiant inconnu : ignoré
    assert hotkeys._dispatch(None, 0, None) == 0
    assert fired == ["m"]


def test_carbon_action_en_echec_ne_remonte_jamais_dans_carbon(carbon):
    hotkeys, fake = carbon
    hotkeys.register("Ctrl+Alt+Cmd+B", _boom)
    fake.pressed_id = 1
    assert hotkeys._dispatch(None, 0, None) == 0  # noErr malgré l'exception


def test_carbon_desinscription(carbon):
    hotkeys, fake = carbon
    hotkeys.register("Ctrl+Alt+Cmd+B", lambda: None)
    hotkeys.register("Ctrl+Alt+Cmd+M", lambda: None)
    hotkeys.unregister_all()
    assert len(fake.unregistered) == 2
    assert hotkeys._callbacks == {} and hotkeys._refs == []


# --- Windows : RegisterHotKey -------------------------------------------------


class FakeUser32:
    def __init__(self, accept=True):
        self.accept = accept
        self.registered: list[tuple] = []
        self.unregistered: list[int] = []

    def RegisterHotKey(self, hwnd, hotkey_id, mods, vk):
        self.registered.append((hwnd, hotkey_id, mods, vk))
        return 1 if self.accept else 0

    def UnregisterHotKey(self, hwnd, hotkey_id):
        self.unregistered.append(hotkey_id)
        return 1


class FakeApp:
    def __init__(self):
        self.filters = []

    def installNativeEventFilter(self, f):
        self.filters.append(f)


def _fake_qt_app(monkeypatch, app):
    """Remplace le `QCoreApplication` que `register()` importe à l'appel.

    Le nom est remplacé dans le module PySide6 plutôt que la méthode sur la
    vraie classe : pytest-qt s'en sert pour sa propre application. Et le vrai
    filtre natif ne doit pas être posé sur la boucle Qt d'un Mac — il y
    recevrait des NSEvent et les lirait comme des MSG Windows.
    """
    import PySide6.QtCore

    monkeypatch.setattr(PySide6.QtCore, "QCoreApplication",
                        type("FakeQCoreApplication", (), {"instance": staticmethod(lambda: app)}))


@pytest.fixture
def win(monkeypatch):
    monkeypatch.setattr(windows_mod, "IS_WINDOWS", True)
    app = FakeApp()
    _fake_qt_app(monkeypatch, app)
    hotkeys = WindowsHotkeys()
    user32 = FakeUser32()
    hotkeys._user32 = user32
    return hotkeys, user32, app


def _wm_hotkey(hotkey_id, message=windows_mod._WM_HOTKEY):
    import ctypes.wintypes as wintypes

    msg = wintypes.MSG()
    msg.message = message
    msg.wParam = hotkey_id
    return msg, ctypes.addressof(msg)


def test_windows_enregistre_sans_repetition_et_pose_un_seul_filtre(win):
    hotkeys, user32, app = win
    assert hotkeys.register("Ctrl+Alt+Cmd+B", lambda: None)
    assert hotkeys.register("Ctrl+Alt+Cmd+M", lambda: None)
    vk, mods = parse_shortcut_windows("Ctrl+Alt+Cmd+B")
    assert user32.registered[0] == (None, 1, mods | windows_mod._MOD_NOREPEAT, vk)
    assert [r[1] for r in user32.registered] == [1, 2]
    assert app.filters == [hotkeys._filter]


def test_windows_refus_du_systeme(win):
    hotkeys, user32, app = win
    user32.accept = False
    assert hotkeys.register("Ctrl+Alt+Cmd+B", lambda: None) is False
    assert hotkeys._callbacks == {} and hotkeys._next_id == 1 and app.filters == []


def test_windows_sans_application_qt_rend_le_raccourci(win, monkeypatch):
    hotkeys, user32, _ = win
    _fake_qt_app(monkeypatch, None)
    assert hotkeys.register("Ctrl+Alt+Cmd+B", lambda: None) is False
    # Réservé puis aussitôt rendu : sans boucle Qt, personne ne lirait WM_HOTKEY.
    assert user32.unregistered == [1]


def test_windows_wm_hotkey_declenche_la_bonne_action(win):
    hotkeys, _, _ = win
    fired = []
    hotkeys.register("Ctrl+Alt+Cmd+B", lambda: fired.append("b"))
    hotkeys.register("Ctrl+Alt+Cmd+M", lambda: fired.append("m"))
    _keep, addr = _wm_hotkey(2)
    hotkeys._on_native_event(addr)
    _keep2, other = _wm_hotkey(1, message=0x0100)  # WM_KEYDOWN : ignoré
    hotkeys._on_native_event(other)
    assert fired == ["m"]


def test_windows_filtre_ne_consomme_jamais_le_message(win):
    hotkeys, _, _ = win
    hotkeys.register("Ctrl+Alt+Cmd+B", lambda: None)
    _keep, addr = _wm_hotkey(1)
    assert hotkeys._filter.nativeEventFilter(b"windows_generic_MSG", addr) == (False, 0)


def test_windows_action_en_echec_ne_remonte_pas(win):
    hotkeys, _, _ = win
    hotkeys.register("Ctrl+Alt+Cmd+B", _boom)
    _keep, addr = _wm_hotkey(1)
    hotkeys._on_native_event(addr)  # ne lève pas


def test_windows_desinscription(win):
    hotkeys, user32, _ = win
    hotkeys.register("Ctrl+Alt+Cmd+B", lambda: None)
    hotkeys.register("Ctrl+Alt+Cmd+M", lambda: None)
    hotkeys.unregister_all()
    assert user32.unregistered == [1, 2] and hotkeys._callbacks == {}


# --- Linux : XGrabKey -----------------------------------------------------------


class FakeX11:
    ROOT = 0xABC

    def __init__(self, keycode=56):
        self.keycode = keycode
        self.grabbed: list[tuple[int, int]] = []
        self.ungrabbed: list[tuple[int, int]] = []
        self.flushes = 0
        self.events: list[tuple[int, int, int]] = []  # (type, keycode, state)
        self.done = threading.Event()

    def XStringToKeysym(self, name):
        return 0x62

    def XKeysymToKeycode(self, display, keysym):
        return self.keycode

    def XDefaultRootWindow(self, display):
        return self.ROOT

    def XGrabKey(self, display, keycode, mods, root, owner_events, pointer_mode, kb_mode):
        assert root == self.ROOT
        self.grabbed.append((keycode, mods))

    def XUngrabKey(self, display, keycode, mods, root):
        self.ungrabbed.append((keycode, mods))

    def XFlush(self, display):
        self.flushes += 1

    def XNextEvent(self, display, event_ref):
        if not self.events:
            self.done.set()
            raise OSError("connexion X fermée")  # fait sortir la pompe
        type_, keycode, state = self.events.pop(0)
        event = event_ref._obj
        event.type = type_
        event.xkey.keycode = keycode
        event.xkey.state = state


@pytest.fixture
def x11(monkeypatch, qtbot):
    monkeypatch.setattr(linux_mod, "IS_LINUX", True)
    hotkeys = LinuxHotkeys()
    fake = FakeX11()
    hotkeys._x11, hotkeys._display = fake, 1
    pumps = []
    monkeypatch.setattr(hotkeys, "_ensure_pump", lambda: pumps.append(True))
    return hotkeys, fake, pumps


def test_x11_saisit_la_touche_sous_toutes_les_combinaisons_de_verrous(x11):
    """Sans les variantes Verr Maj / Verr Num, le raccourci cesserait de
    marcher dès qu'un verrou est allumé — X11 compare l'état exact."""
    hotkeys, fake, pumps = x11
    assert hotkeys.register("Ctrl+Alt+Cmd+B", lambda: None)
    _, mods = parse_shortcut_x11("Ctrl+Alt+Cmd+B")
    assert fake.grabbed == [(56, mods | lock) for lock in linux_mod._X11_LOCK_MASKS]
    assert fake.flushes == 1 and pumps == [True]


def test_x11_touche_absente_du_clavier(x11):
    hotkeys, fake, pumps = x11
    fake.keycode = 0
    assert hotkeys.register("Ctrl+Alt+Cmd+B", lambda: None) is False
    assert fake.grabbed == [] and pumps == []


def test_x11_pompe_ne_relaie_que_les_frappes_reservees(x11, qtbot):
    hotkeys, fake, _ = x11
    fired = []
    hotkeys.register("Ctrl+Alt+Cmd+B", lambda: fired.append("b"))
    _, mods = parse_shortcut_x11("Ctrl+Alt+Cmd+B")
    fake.events = [
        (3, 56, mods),                    # KeyRelease : ignoré
        (linux_mod._KEY_PRESS, 57, mods),  # autre touche : ignorée
        (linux_mod._KEY_PRESS, 56, mods | 2),  # Verr Maj allumé : reconnu
    ]
    pump = threading.Thread(target=hotkeys._pump)
    pump.start()
    pump.join(timeout=2)
    assert fake.done.is_set() and not pump.is_alive()
    qtbot.waitUntil(lambda: fired == ["b"], timeout=500)


def test_x11_action_en_echec_ne_tue_pas_le_thread_qt(x11, qtbot):
    hotkeys, _, _ = x11
    hotkeys._invoker._run(_boom)  # ne lève pas


def test_x11_desinscription(x11):
    hotkeys, fake, _ = x11
    hotkeys.register("Ctrl+Alt+Cmd+B", lambda: None)
    hotkeys.unregister_all()
    assert sorted(fake.ungrabbed) == sorted(fake.grabbed)
    assert hotkeys._callbacks == {} and hotkeys._stop.is_set()
