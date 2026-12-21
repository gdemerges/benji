"""Menu tray : les gestes faits **hors de la fenêtre**, pendant une visio.

Chacun doit se voir confirmé (bulle système) : croire le micro coupé ou la
réunion conservée alors que non est le pire des états (cf. benji/ui/CLAUDE.md).
"""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import benji.ui.tray as tray_mod
from benji import meetings
from benji.ui.account_controller import AccountController
from benji.ui.splash import SplashWindow
from benji.ui.widgets.pending_item import PendingItem


@pytest.fixture
def messages(monkeypatch, qapp):
    sent: list[tuple[str, str]] = []
    monkeypatch.setattr(tray_mod.QSystemTrayIcon, "showMessage",
                        lambda self, title, msg, *a: sent.append((title, msg)))
    monkeypatch.setattr(tray_mod.QSystemTrayIcon, "show", lambda self: None)
    return sent


def _action(tray, needle):
    for a in tray.contextMenu().actions():
        if needle.lower() in a.text().lower():
            return a
    raise AssertionError(f"pas d'entrée « {needle} » : {[a.text() for a in tray.contextMenu().actions()]}")


def _texts(tray):
    return [a.text() for a in tray.contextMenu().actions() if a.text()]


def _tray(**kw):
    kw.setdefault("session", None)
    return tray_mod.build_tray(MagicMock(), MagicMock(), **kw)


def test_pause_micro_change_de_libelle_selon_l_etat(messages):
    state = {"paused": False}

    def toggle():
        state["paused"] = not state["paused"]
        return state["paused"]

    tray = _tray(toggle_pause=toggle, is_paused=lambda: state["paused"])
    _action(tray, "suspendre le micro").trigger()
    assert _action(tray, "reprendre le micro")
    # Basculé ailleurs (fenêtre, raccourci global) : relu à l'ouverture du menu.
    state["paused"] = False
    tray.contextMenu().aboutToShow.emit()
    assert _action(tray, "suspendre le micro")


def test_marquer_un_moment_confirme_par_une_bulle(messages):
    results = iter([True, False])
    tray = _tray(mark_moment=lambda: next(results))
    _action(tray, "marquer ce moment").trigger()
    _action(tray, "marquer ce moment").trigger()
    assert messages[0][1] == "Moment marqué."
    assert "Rien à marquer" in messages[1][1]


def test_conserver_la_reunion_verse_et_se_desactive(messages):
    state = {"saving": False}

    def save():
        state["saving"] = True
        return 3

    tray = _tray(save_meeting=save, is_saving=lambda: state["saving"])
    action = _action(tray, "conserver cette réunion")
    assert action.isEnabled()
    action.trigger()
    assert not action.isEnabled() and action.text() == "Réunion conservée"
    assert "3 ligne(s)" in messages[-1][1]


def test_conserver_sans_rien_a_verser_le_dit_aussi(messages):
    tray = _tray(save_meeting=lambda: 0, is_saving=lambda: True)
    _action(tray, "conserver cette réunion").trigger()
    assert messages[-1][1] == "Ce qui suit est écrit dans l'historique."


def test_nouvelle_reunion_reinitialise_l_accord_et_la_liste(messages, monkeypatch):
    reset = []
    history = MagicMock()
    started = meetings.current_meeting()
    tray = tray_mod.build_tray(history, MagicMock(), session=None,
                               on_new_meeting=lambda: reset.append(True))
    _action(tray, "nouvelle réunion").trigger()
    assert meetings.current_meeting_id() != started.id
    assert reset == [True]
    history.reload_meetings.assert_called_once()
    assert messages[-1][0] == "Benji — nouvelle réunion"


def test_entrees_optionnelles_absentes_sans_leur_callback(messages):
    texts = _texts(_tray())
    for absent in ("Suspendre le micro", "Marquer ce moment", "Conserver cette réunion",
                   "Afficher fenêtre", "Préférences…"):
        assert absent not in texts
    assert texts[-1] == "Quitter Benji"


def test_nouvelle_reunion_laisse_d_abord_regler_l_attente(messages):
    started = meetings.current_meeting()
    seen = []
    tray = _tray(before_new_meeting=lambda: seen.append(meetings.current_meeting_id()))
    _action(tray, "nouvelle réunion").trigger()
    assert seen == [started.id]


def test_quitter_rend_la_main_a_l_arret_propre(messages, monkeypatch, qapp):
    """Un `os._exit(0)` suivait `quit()` : `shutdown()` ne tournait jamais."""
    import os

    from PySide6.QtCore import QTimer

    monkeypatch.setattr(os, "_exit", lambda code: pytest.fail("process tué"))
    tray = _tray()
    QTimer.singleShot(0, _action(tray, "quitter benji").trigger)
    QTimer.singleShot(2000, lambda: qapp.exit(1))  # filet : « Quitter » sans effet
    assert qapp.exec() == 0


class FakeSession:
    def __init__(self, authenticated, email="marie@example.org"):
        self.is_authenticated = authenticated
        self.email = email
        self.logged_out = False
        self.token = "tok"

    def logout(self):
        self.logged_out = True
        self.is_authenticated = False

    def access_token(self):
        return self.token


def test_section_compte_suit_l_etat_de_connexion(messages):
    session = FakeSession(authenticated=False)
    tray = _tray(session=session)
    assert "Se connecter…" in _texts(tray)
    session.is_authenticated = True
    tray.contextMenu().aboutToShow.emit()
    texts = _texts(tray)
    assert "Se connecter…" not in texts
    assert {"marie@example.org", "Passer Pro…", "Gérer l'abonnement…",
            "Se déconnecter"} <= set(texts)
    # Le tronc commun survit à la reconstruction, Quitter reste en dernier.
    assert "Signaler un problème…" in texts and texts[-1] == "Quitter Benji"
    tray.contextMenu().aboutToShow.emit()
    assert _texts(tray).count("Se déconnecter") == 1


def test_deconnexion_notifie(messages):
    session = FakeSession(authenticated=True)
    tray = _tray(session=session)
    _action(tray, "se déconnecter").trigger()
    assert session.logged_out
    assert messages[-1][0] == "Benji — Déconnecté"


# --- facturation : réseau hors thread Qt, erreurs par signal ------------------


def _run_billing(qtbot, session, fn):
    notes = []
    ctrl = AccountController(session, "https://api.example", lambda *a: notes.append(a))
    errors = []
    ctrl.failed.connect(errors.append)
    done = threading.Event()

    def wrapped(token):
        try:
            fn(token)
        finally:
            done.set()

    ctrl._run(wrapped)
    return ctrl, errors, done


def test_facturation_appelle_le_backend_avec_le_jeton_frais(qtbot):
    seen = []
    _, errors, done = _run_billing(qtbot, FakeSession(True), seen.append)
    assert done.wait(2)
    assert seen == ["tok"] and errors == []


def test_facturation_sans_jeton_explique_pourquoi(qtbot):
    for authenticated, expected in ((True, "injoignable"), (False, "expirée")):
        session = FakeSession(authenticated)
        session.token = None
        ctrl, errors, _ = _run_billing(qtbot, session, lambda t: None)  # ctrl gardé : son signal
        qtbot.waitUntil(lambda: bool(errors), timeout=1000)
        assert expected in errors[0]


def test_facturation_erreur_reseau_remonte_par_signal(qtbot):
    def fail(token):
        raise ConnectionError("402 Payment Required")

    session = FakeSession(True)
    ctrl = AccountController(session, "u", lambda *a: None)
    errors = []
    ctrl.failed.connect(errors.append)
    ctrl._run(fail)
    qtbot.waitUntil(lambda: bool(errors), timeout=1000)
    assert errors == ["402 Payment Required"]


def test_checkout_et_portail_passent_par_le_module_billing(qtbot, monkeypatch):
    import benji.billing as billing

    calls = []
    monkeypatch.setattr(billing, "open_checkout", lambda url, tok: calls.append(("checkout", url, tok)))
    monkeypatch.setattr(billing, "open_portal", lambda url, tok: calls.append(("portal", url, tok)))
    ctrl = AccountController(FakeSession(True), "https://api.example", lambda *a: None)
    ctrl.open_checkout()
    ctrl.open_portal()
    qtbot.waitUntil(lambda: len(calls) == 2, timeout=1000)
    assert sorted(calls) == [("checkout", "https://api.example", "tok"),
                             ("portal", "https://api.example", "tok")]


# --- révéler les logs -----------------------------------------------------------


def test_reveler_les_logs_selectionne_le_fichier_dans_le_finder(monkeypatch, tmp_path, qapp):
    log_file = tmp_path / "benji.log"
    log_file.write_text("")
    monkeypatch.setattr(tray_mod, "log_file_path", lambda: log_file)
    monkeypatch.setattr(tray_mod.sys, "platform", "darwin")
    ran = []
    monkeypatch.setattr(tray_mod.subprocess, "run", lambda cmd, check: ran.append(cmd))
    tray_mod.reveal_logs()
    assert ran == [["open", "-R", str(log_file)]]


def test_reveler_les_logs_retombe_sur_le_dossier(monkeypatch, tmp_path, qapp):
    """Hors macOS, ou si `open -R` échoue, ou sans fichier : on ouvre le dossier."""
    opened = []
    monkeypatch.setattr(tray_mod.QDesktopServices, "openUrl",
                        staticmethod(lambda u: opened.append(u.toLocalFile())))
    monkeypatch.setattr(tray_mod, "log_file_path", lambda: tmp_path / "absent.log")
    monkeypatch.setattr(tray_mod, "log_dir", lambda: tmp_path)
    tray_mod.reveal_logs()
    # Path, pas str : QUrl rend des « / » là où Windows écrit des « \\ ».
    assert [Path(p) for p in opened] == [tmp_path]


# --- petits widgets -------------------------------------------------------------


def test_pending_item_affiche_l_echec_tronque(qapp):
    item = PendingItem()
    assert item.bar.maximum() == 0  # indéterminée pendant la génération
    item.set_failed("x" * 200)
    assert item.label.text() == "Échec — " + "x" * 80
    assert item.bar.isHidden()
    item.apply_theme()  # rechargement de thème : ne lève pas


def test_splash_mis_a_jour_depuis_un_autre_fil(qtbot):
    splash = SplashWindow()
    qtbot.addWidget(splash)
    t = threading.Thread(target=splash.set_status, args=("Chargement du modèle…",))
    t.start()
    t.join()
    qtbot.waitUntil(lambda: splash._status.text() == "Chargement du modèle…", timeout=500)
