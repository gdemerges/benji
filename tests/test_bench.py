"""Banc STT : métriques pures et plomberie du corpus — aucun moteur chargé."""

import json
import wave

import numpy as np
import pytest

from benji.bench import __main__ as bench
from benji.bench.metrics import ErrorRate, cer, edit_distance, normalize, percentile, wer


def test_normalize_ignore_la_mise_en_forme_mais_garde_les_accents():
    # Typographie française de postprocessing.py : insécables, guillemets.
    assert normalize("« Bonjour » : ça va ?") == "bonjour ça va"
    assert normalize("L'équipe") == "l équipe"
    assert normalize("à") != normalize("a")


def test_edit_distance():
    assert edit_distance([], ["a"]) == 1
    assert edit_distance(["a", "b", "c"], ["a", "x", "c"]) == 1
    assert edit_distance(["a", "b"], ["b"]) == 1
    assert edit_distance(list("kitten"), list("sitting")) == 3


def test_wer_compte_substitutions_insertions_suppressions():
    assert wer("le point budget", "le point budget").rate == 0
    assert wer("le point budget", "le budget").errors == 1
    assert wer("le point budget", "le point du budget").errors == 1
    assert wer("le point budget", "la pointe budget").errors == 2
    assert wer("Bonjour, à tous.", "bonjour à tous") == ErrorRate(0, 3)


def test_wer_reference_vide_ne_divise_pas_par_zero():
    assert wer("", "bruit").rate == 1.0
    assert wer("", "").rate == 0.0


def test_cer_est_plus_fin_que_le_wer_sur_un_nom_propre():
    assert wer("Datadog", "Datado").rate == 1.0
    assert cer("Datadog", "Datado").rate == pytest.approx(1 / 7)


def test_error_rates_s_additionnent_en_pondérant_par_le_volume():
    total = ErrorRate(1, 10) + ErrorRate(0, 90)
    assert total.rate == pytest.approx(0.01)


def test_percentile():
    assert percentile([], 50) is None
    assert percentile([42.0], 95) == 42.0
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)


def _write_wav(path, rate=16000, channels=1, seconds=0.1):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.zeros(int(rate * seconds) * channels, dtype="<i2").tobytes())


def test_read_wav_refuse_un_format_que_le_pipeline_ne_recevrait_jamais(tmp_path):
    good, bad = tmp_path / "ok.wav", tmp_path / "bad.wav"
    _write_wav(good)
    _write_wav(bad, rate=44100)
    audio = bench.read_wav(good)
    assert audio.dtype == np.float32 and len(audio) == 1600
    with pytest.raises(bench.BenchError, match="afconvert"):
        bench.read_wav(bad)


def test_find_pairs_ignore_un_wav_sans_reference(tmp_path, capsys):
    _write_wav(tmp_path / "a.wav")
    (tmp_path / "a.txt").write_text("bonjour")
    _write_wav(tmp_path / "b.wav")
    assert [w.name for w, _ in bench.find_pairs(tmp_path)] == ["a.wav"]
    assert "b.wav" in capsys.readouterr().err


def _result(wer_value, final_ms):
    row = bench._summary(ErrorRate(int(wer_value * 100), 100), ErrorRate(0, 400),
                         [50.0, 60.0], [final_ms], 0, 1, 10.0, 500.0)
    return {"meta": {"partial_engine": "p", "final_engine": "f", "load_s": 1.0,
                     "machine": "m", "git": "abc", "date": "d"},
            "files": [{"file": "x.wav", **row}], "total": row}


def test_render_compare_a_la_mesure_de_reference():
    out = bench.render(_result(0.05, 100.0), baseline=_result(0.10, 150.0))
    assert "TOTAL" in out
    assert "10.0% → 5.0% (-5.0 pt)" in out
    assert "150 → 100 ms (-50)" in out


class _FakeRig:
    def __init__(self, stt_config, glossary):
        self.glossary = glossary
        self.transcriber = type("T", (), {"backend": type("B", (), {"name": "p"}),
                                          "final_backend": type("B", (), {"name": "f"})})

    def run(self, audio, vad_config):
        return {"text": "propos confidentiels du client", "partial_ms": [50.0],
                "final_ms": [100.0], "rescues": 1}


def test_le_resultat_sauvegarde_ne_contient_aucun_texte(tmp_path, monkeypatch):
    # Le JSON est fait pour être gardé et comparé : le contenu transcrit (des
    # propos de réunion) et la référence ne doivent jamais s'y trouver.
    monkeypatch.setattr(bench, "Rig", _FakeRig)
    _write_wav(tmp_path / "a.wav")
    (tmp_path / "a.txt").write_text("propos confidentiels du client")
    result = bench.run_bench(tmp_path, None, None, show_text=False)
    dumped = json.dumps(result)
    assert "confidentiels" not in dumped
    assert result["total"]["wer"] == 0 and result["total"]["rescues"] == 1


def test_corpus_absent(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("benji.logging_config.setup_logging", lambda *a, **k: None)
    assert bench.main([str(tmp_path / "nope")]) == 2
    assert "introuvable" in capsys.readouterr().err
