"""Historique : découpage par réunion, permissions, correction, et coût de `add`.

`add()` est sur le chemin chaud (un appel par segment final, depuis le thread
STT) : il ajoute une ligne et ne relit rien.
"""

import json
import os
import stat

import pytest

from benji import meetings
from benji.history import TranscriptionHistory


@pytest.fixture
def history(tmp_path):
    return TranscriptionHistory(path=tmp_path / "history.jsonl")


def test_add_tague_la_reunion_courante(history):
    history.add("bonjour")
    entries = history.get_recent()
    assert entries[0]["text"] == "bonjour"
    assert entries[0]["meeting"] == meetings.current_meeting().id


@pytest.mark.posix_perms
def test_fichier_cree_en_0600(history):
    history.add("secret de réunion")
    mode = stat.S_IMODE(os.stat(history.history_file).st_mode)
    assert mode == 0o600


def test_add_ne_relit_jamais_le_fichier(history, monkeypatch):
    monkeypatch.setattr(history, "_iter_entries", lambda: pytest.fail("relecture"))
    monkeypatch.setattr(history, "_rewrite", lambda *a, **k: pytest.fail("réécriture"))
    for i in range(50):
        history.add(f"segment {i}")
    assert len(history.history_file.read_text(encoding="utf-8").splitlines()) == 50


def test_rien_n_est_tronque(history):
    """Un plafond de 20 000 entrées effaçait en silence les réunions anciennes."""
    line = json.dumps({"timestamp": "2026-01-01T10:00:00", "text": "x", "meeting": "vieille"})
    history.history_file.write_text((line + "\n") * 21000, encoding="utf-8")
    history.add("nouvelle")
    assert len(history.get_for_meeting("vieille")) == 21000


def test_get_for_meeting_filtre(history):
    first = meetings.current_meeting().id
    history.add("dans la première")
    second = meetings.start_meeting().id
    history.add("dans la seconde")

    assert [e["text"] for e in history.get_for_meeting(first)] == ["dans la première"]
    assert [e["text"] for e in history.get_for_meeting(second)] == ["dans la seconde"]


def test_entrees_heritees_regroupees_sous_legacy(history):
    # Entrée écrite par une version antérieure : pas de champ `meeting`.
    history.history_file.write_text(
        json.dumps({"timestamp": "2026-01-01T10:00:00", "text": "ancienne"}) + "\n",
        encoding="utf-8",
    )
    history.add("nouvelle")

    assert history.has_legacy_entries() is True
    legacy = history.get_for_meeting(meetings.LEGACY_ID)
    assert [e["text"] for e in legacy] == ["ancienne"]


def test_clear_cible_une_seule_reunion(history):
    first = meetings.current_meeting().id
    history.add("à garder")
    second = meetings.start_meeting().id
    history.add("à effacer")

    history.clear(second)

    assert [e["text"] for e in history.get_for_meeting(first)] == ["à garder"]
    assert history.get_for_meeting(second) == []


def test_clear_global_supprime_tout(history):
    history.add("tout")
    history.clear()
    assert history.get_recent() == []


def test_ligne_corrompue_ignoree(history):
    history.add("valide")
    with open(history.history_file, "a", encoding="utf-8") as f:
        f.write("{ceci n'est pas du json\n")
    assert [e["text"] for e in history.get_recent()] == ["valide"]


def test_migration_depuis_le_cache_legacy(isolated_home):
    """Les données de `~/.cache/benji` sont récupérées, pas abandonnées."""
    legacy_dir = isolated_home / ".cache" / "benji"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "history.jsonl").write_text(
        json.dumps({"timestamp": "2026-01-01T10:00:00", "text": "réunion d'avant"}) + "\n",
        encoding="utf-8",
    )

    history = TranscriptionHistory()

    assert [e["text"] for e in history.get_recent()] == ["réunion d'avant"]
    assert not (legacy_dir / "history.jsonl").exists()


def test_une_entree_versee_garde_son_heure_et_ouvre_la_reunion_a_cette_heure(history):
    """Ce qui précédait l'accord de conservation est versé plus tard : l'entrée
    porte l'heure où c'était dit, et la réunion qu'elle ouvre commence alors."""
    from datetime import datetime

    said_at = datetime(2026, 9, 24, 9, 30)
    history.add("Premier point.", timestamp=said_at)

    entry = history.get_recent()[0]
    assert entry["timestamp"] == said_at.isoformat()
    assert meetings.current_meeting().started_at == said_at


# --- corriger et supprimer une phrase ---


def test_corriger_une_phrase_ne_touche_qu_elle(history):
    for text in ("On utilise data dogue.", "On utilise data dogue.", "Fin."):
        history.add(text, speaker="A")
    premiere, *_ = history.get_for_meeting(meetings.current_meeting_id())

    assert history.correct_entry(premiere, " On utilise Datadog. ")

    entries = history.get_for_meeting(meetings.current_meeting_id())
    assert [e["text"] for e in entries] == [
        "On utilise Datadog.", "On utilise data dogue.", "Fin."]
    assert entries[0]["timestamp"] == premiere["timestamp"]
    assert entries[0]["speaker"] == "A"


def test_corriger_refuse_le_vide_et_ce_qui_n_existe_plus(history):
    history.add("Une phrase.")
    entry = history.get_recent()[0]
    assert not history.correct_entry(entry, "   ")
    assert history.delete_entry(entry)
    assert not history.correct_entry(entry, "Trop tard.")
    assert not history.delete_entry(entry)
    assert history.get_recent() == []


@pytest.mark.posix_perms
def test_une_correction_garde_les_permissions(history):
    history.add("secret")
    history.correct_entry(history.get_recent()[0], "secret corrigé")
    assert stat.S_IMODE(os.stat(history.history_file).st_mode) == 0o600


def test_une_ligne_illisible_survit_sauf_si_sa_reunion_est_effacee(history):
    history.add("a")
    first = meetings.current_meeting_id()
    second = meetings.start_meeting().id
    history.add("b")
    with open(history.history_file, "a", encoding="utf-8") as f:
        f.write(f'{{"text": "coupée", "meeting": "{first}"\n')

    history.correct_entry(history.get_for_meeting(second)[0], "b corrigé")
    history.clear(second)
    assert "coupée" in history.history_file.read_text(encoding="utf-8")

    history.clear(first)
    assert history.history_file.read_text(encoding="utf-8") == ""


def test_ecrire_pendant_un_effacement_ne_perd_rien(tmp_path):
    """Le transcripteur et la fenêtre Réunions ont chacun leur instance : le
    verrou doit être celui du fichier, pas celui de l'objet."""
    import threading

    path = tmp_path / "h.jsonl"
    writer, eraser = TranscriptionHistory(path), TranscriptionHistory(path)

    def write():
        for i in range(300):
            writer.add(f"s{i}", meeting_id="garder")

    t = threading.Thread(target=write)
    t.start()
    while t.is_alive():
        eraser.clear("autre")
    t.join()
    assert len(writer.get_for_meeting("garder")) == 300
