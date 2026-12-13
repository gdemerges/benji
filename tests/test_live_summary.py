"""Résumé en direct : quoi résumer, quand, et sans rien perdre entre deux passes."""

from datetime import datetime, timedelta

import pytest

import benji.llm.live_summary as live_mod
from benji import meetings
from benji.llm.live_summary import LiveSummarizer

T0 = datetime(2026, 12, 13, 10, 0, 0)


@pytest.fixture
def calls(monkeypatch):
    seen: list[list[str]] = []

    def fake_summarize(entries, on_token=None):
        seen.append([e["text"] for e in entries])
        if on_token is not None:
            on_token("…")
        return f"résumé de {len(entries)}"

    monkeypatch.setattr(live_mod, "summarize", fake_summarize)
    return seen


def _make(**kw):
    out = []
    s = LiveSummarizer(
        interval_seconds=kw.pop("interval", 60), session_start=T0,
        on_summary=lambda text, at: out.append(text), **kw,
    )
    return s, out


def _say(s, text, at, meeting_id="m1"):
    s.history.add(text, meeting_id=meeting_id, timestamp=at)


def test_attend_d_avoir_assez_de_matiere(calls):
    s, out = _make(min_new_entries=3)
    _say(s, "un", T0 + timedelta(seconds=1))
    _say(s, "deux", T0 + timedelta(seconds=2))
    s._tick()
    assert calls == [] and out == []
    _say(s, "trois", T0 + timedelta(seconds=3))
    s._tick()
    assert calls == [["un", "deux", "trois"]]
    assert out == ["résumé de 3"]


def test_ne_resume_que_la_reunion_en_cours(calls, monkeypatch):
    s, _ = _make(min_new_entries=1)
    monkeypatch.setattr(meetings, "current_meeting_id", lambda: "m2")
    _say(s, "ancienne", T0 + timedelta(seconds=1), meeting_id="m1")
    _say(s, "courante", T0 + timedelta(seconds=2), meeting_id="m2")
    s._tick()
    assert calls == [["courante"]]


def test_ce_qui_est_dit_pendant_la_generation_n_est_pas_perdu(monkeypatch):
    """Régression : le curseur avançait jusqu'à la *fin* de la génération.

    Une phrase dite pendant que le modèle rédigeait portait un horodatage
    antérieur à ce curseur, et n'entrait dans aucun résumé.
    """
    s, _ = _make(min_new_entries=1)
    seen: list[list[str]] = []
    clock = iter([T0 + timedelta(seconds=10), T0 + timedelta(seconds=11),
                  T0 + timedelta(seconds=30), T0 + timedelta(seconds=40),
                  T0 + timedelta(seconds=41), T0 + timedelta(seconds=60)])

    class FakeDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return next(clock)

    monkeypatch.setattr(live_mod, "datetime", FakeDatetime)

    def slow_summarize(entries, on_token=None):
        seen.append([e["text"] for e in entries])
        if len(seen) == 1:
            # Dit pendant la génération, après la lecture de l'historique.
            _say(s, "pendant", T0 + timedelta(seconds=20))
        return "ok"

    monkeypatch.setattr(live_mod, "summarize", slow_summarize)
    _say(s, "avant", T0 + timedelta(seconds=5))
    s._tick()
    s._tick()
    assert seen == [["avant"], ["pendant"]]


def test_un_resume_vide_ne_fait_pas_avancer_le_curseur(monkeypatch):
    s, out = _make(min_new_entries=1)
    monkeypatch.setattr(live_mod, "summarize", lambda entries, on_token=None: "")
    _say(s, "un", T0 + timedelta(seconds=1))
    s._tick()
    assert out == [] and s._last_run_at == T0


def test_une_erreur_ne_tue_pas_le_fil_et_ne_logue_pas_le_contenu(monkeypatch, caplog):
    s, out = _make(min_new_entries=1)

    def boom(entries, on_token=None):
        raise RuntimeError("propos confidentiels")

    monkeypatch.setattr(live_mod, "summarize", boom)
    _say(s, "un", T0 + timedelta(seconds=1))
    s._tick()  # ne lève pas
    assert out == []
    assert "RuntimeError" in caplog.text
    assert "confidentiels" not in caplog.text


def test_signale_le_debut_et_streame_les_jetons(calls):
    started, chunks = [], []
    s, _ = _make(min_new_entries=1, on_summary_start=started.append,
                 on_summary_chunk=chunks.append)
    _say(s, "un", T0 + timedelta(seconds=1))
    s._tick()
    assert len(started) == 1 and chunks == ["…"]


def test_intervalle_nul_ne_demarre_aucun_fil():
    s, _ = _make(interval=0)
    s.start()
    assert s._thread is None


def test_le_fil_s_arrete(calls):
    s, _ = _make(interval=0.01)
    s.start()
    s.stop()
    s._thread.join(timeout=1)
    assert not s._thread.is_alive()
