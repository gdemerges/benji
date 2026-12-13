"""Banc de non-régression STT sur un corpus local.

    uv run python -m benji.bench                     # corpus par défaut
    uv run python -m benji.bench CORPUS --save r.json
    uv run python -m benji.bench --baseline r.json   # compare à une mesure passée

**Corpus** : un dossier de paires `nom.wav` + `nom.txt` (transcription de
référence). WAV mono 16 kHz 16 bits — `afconvert -f WAVE -d LEI16@16000 -c 1
in.m4a out.wav` convertit n'importe quel enregistrement macOS. Un
`glossary.txt` facultatif à la racine tient lieu de glossaire, pour que la
mesure ne dépende pas de celui de l'utilisateur. Par défaut le corpus vit dans
les données utilisateur (`…/Benji/bench`) : **jamais dans le dépôt**, ce sont
des voix et des propos de réunion.

**Ce qui est mesuré** : la vraie chaîne — Silero VAD découpe le fichier comme
il découperait le micro, puis le `Transcriber` joue partielles et finals avec
les moteurs configurés. Rien n'est écrit sur disque (portillon de conservation
fermé) et le texte n'apparaît qu'avec `--show-text`, jamais dans `--save`.

Rappel (`benji/stt/CLAUDE.md`) : de l'audio de synthèse ne fait pas dériver
Parakeet. Pour juger l'hybride, il faut de la vraie parole.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import wave
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from queue import Empty, Queue

import numpy as np

from benji.bench.metrics import ErrorRate, cer, percentile, wer
from benji.config import AudioConfig, STTConfig, VADConfig

SAMPLE_RATE = 16000


class BenchError(Exception):
    pass


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate()) != (1, 2, SAMPLE_RATE):
            raise BenchError(
                f"{path.name} : attendu mono 16 bits 16 kHz — convertir avec "
                f"`afconvert -f WAVE -d LEI16@16000 -c 1 {path.name} sortie.wav`"
            )
        frames = w.readframes(w.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


def find_pairs(corpus: Path) -> list[tuple[Path, Path]]:
    pairs = []
    for wav in sorted(corpus.glob("*.wav")):
        ref = wav.with_suffix(".txt")
        if ref.exists():
            pairs.append((wav, ref))
        else:
            print(f"  ⚠ {wav.name} ignoré : pas de {ref.name}", file=sys.stderr)
    return pairs


class Rig:
    """Les moteurs, chargés une fois pour tout le corpus."""

    def __init__(self, stt_config: STTConfig, glossary: str | None):
        from benji.stt.backend import HybridFinalBackend
        from benji.stt.lexicon import compile_terms, parse_glossary
        from benji.stt.transcriber import Transcriber

        self.transcriber = Transcriber(Queue(), Queue(), stt_config, sample_rate=SAMPLE_RATE)
        self.transcriber._lexicon = compile_terms(parse_glossary(glossary or ""))
        self.rescues = 0
        self._warm_up(HybridFinalBackend)
        final = self.transcriber.final_backend
        if isinstance(final, HybridFinalBackend):
            slow_transcribe = final.slow.transcribe

            def counted(audio):
                self.rescues += 1
                return slow_transcribe(audio)

            final.slow.transcribe = counted

    def _warm_up(self, hybrid_cls) -> None:
        """Charge et préchauffe **tous** les moteurs avant la première mesure.

        L'app charge Whisper paresseusement, au premier segment qui le réclame :
        sans ce préchauffage, ce chargement (plusieurs secondes) tomberait dans
        la latence du premier final mesuré et écraserait les percentiles. Le
        banc mesure le régime établi ; le coût de chargement est dans `load_s`.
        """
        t = self.transcriber
        t.warmup()
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
        final = t.final_backend
        if isinstance(final, hybrid_cls):
            # Sur le fil dédié de l'hybride : c'est lui qui possède le stream MLX
            # de Whisper (cf. HybridFinalBackend).
            final._slow_pool().submit(lambda: list(final.slow.transcribe(silence))).result()
        elif not getattr(final, "eager_warmup", True):
            list(final.transcribe(silence))

    def run(self, audio: np.ndarray, vad_config: VADConfig) -> dict:
        from benji.audio.vad import VADProcessor

        t = self.transcriber
        t.display_queue = Queue()
        t._reset_partial_state()
        segments: Queue = Queue()
        audio_config = AudioConfig()
        vad = VADProcessor(Queue(), segments, audio_config, vad_config)
        rescues_before = self.rescues
        partial_ms: list[float] = []
        final_ms: list[float] = []

        def drain() -> None:
            while True:
                try:
                    item = segments.get_nowait()
                except Empty:
                    return
                t0 = time.perf_counter()
                t._run_segment(item["audio"], item["is_final"], item.get("context_s", 0.0))
                (final_ms if item["is_final"] else partial_ms).append(
                    (time.perf_counter() - t0) * 1000
                )

        chunk = audio_config.chunk_size
        # Assez de silence en queue pour que le VAD clôture le dernier énoncé
        # comme il le ferait en vrai.
        tail = np.zeros(int(SAMPLE_RATE * (vad_config.silence_duration_ms / 1000 + 0.5)),
                        dtype=np.float32)
        padded = np.concatenate([audio, tail])
        for i in range(0, len(padded) - chunk + 1, chunk):
            vad.process_chunk(padded[i:i + chunk])
            drain()
        if vad.is_speaking:
            vad._flush_segment(is_final=True)
            drain()

        texts = []
        while True:
            try:
                msg = t.display_queue.get_nowait()
            except Empty:
                break
            if msg.get("type") == "final_text" and msg.get("text") and not msg.get("drop"):
                texts.append(msg["text"])
        return {
            "text": " ".join(texts),
            "partial_ms": partial_ms,
            "final_ms": final_ms,
            "rescues": self.rescues - rescues_before,
        }


def _git_rev() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
            check=True, cwd=Path(__file__).resolve().parent,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _fmt_ms(v: float | None) -> str:
    return "—" if v is None else f"{v:.0f}"


def _summary(error: ErrorRate, char: ErrorRate, partial: list, final: list,
             rescues: int, finals: int, audio_s: float, compute_ms: float) -> dict:
    return {
        "wer": round(error.rate, 4), "words": error.total,
        "cer": round(char.rate, 4),
        "partial_p50_ms": percentile(partial, 50), "partial_p95_ms": percentile(partial, 95),
        "final_p50_ms": percentile(final, 50), "final_p95_ms": percentile(final, 95),
        "finals": finals, "rescues": rescues,
        "audio_s": round(audio_s, 2), "rtf": round(compute_ms / 1000 / max(audio_s, 1e-9), 3),
    }


def run_bench(corpus: Path, stt_config: STTConfig, vad_config: VADConfig,
              show_text: bool) -> dict:
    pairs = find_pairs(corpus)
    if not pairs:
        raise BenchError(f"Aucune paire .wav/.txt dans {corpus}")
    glossary_file = corpus / "glossary.txt"
    glossary = glossary_file.read_text(encoding="utf-8") if glossary_file.exists() else None

    t0 = time.perf_counter()
    rig = Rig(stt_config, glossary)
    load_s = time.perf_counter() - t0

    files = []
    tot_w, tot_c = ErrorRate(0, 0), ErrorRate(0, 0)
    all_partial: list[float] = []
    all_final: list[float] = []
    tot_rescues = tot_finals = 0
    tot_audio = tot_compute = 0.0
    for wav, ref in pairs:
        audio = read_wav(wav)
        out = rig.run(audio, vad_config)
        reference = ref.read_text(encoding="utf-8")
        w, c = wer(reference, out["text"]), cer(reference, out["text"])
        audio_s = len(audio) / SAMPLE_RATE
        compute = sum(out["partial_ms"]) + sum(out["final_ms"])
        files.append({"file": wav.name, **_summary(
            w, c, out["partial_ms"], out["final_ms"], out["rescues"],
            len(out["final_ms"]), audio_s, compute)})
        if show_text:
            print(f"\n── {wav.name}\n   réf : {reference.strip()}\n   hyp : {out['text']}")
        tot_w, tot_c = tot_w + w, tot_c + c
        all_partial += out["partial_ms"]
        all_final += out["final_ms"]
        tot_rescues += out["rescues"]
        tot_finals += len(out["final_ms"])
        tot_audio += audio_s
        tot_compute += compute

    t = rig.transcriber
    return {
        "meta": {
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "git": _git_rev(),
            "machine": f"{platform.system()} {platform.machine()}",
            "partial_engine": t.backend.name,
            "final_engine": t.final_backend.name,
            "load_s": round(load_s, 1),
        },
        "files": files,
        "total": _summary(tot_w, tot_c, all_partial, all_final, tot_rescues,
                          tot_finals, tot_audio, tot_compute),
    }


_COLUMNS = [("wer", "WER", "{:.1%}"), ("cer", "CER", "{:.1%}"),
            ("partial_p50_ms", "part. p50", None), ("partial_p95_ms", "part. p95", None),
            ("final_p50_ms", "final p50", None), ("final_p95_ms", "final p95", None),
            ("rescues", "repris", "{}"), ("rtf", "RTF", "{:.2f}")]


def _cell(row: dict, key: str, fmt: str | None) -> str:
    v = row.get(key)
    if fmt is None:
        return _fmt_ms(v)
    return "—" if v is None else fmt.format(v)


def render(result: dict, baseline: dict | None = None) -> str:
    meta = result["meta"]
    lines = [f"Moteurs : {meta['partial_engine']} / {meta['final_engine']} · "
             f"chargement {meta['load_s']} s · {meta['machine']} · {meta['git']}"]
    width = max([len(f["file"]) for f in result["files"]] + [6])
    header = "fichier".ljust(width) + "".join(f"{h:>11}" for _, h, _ in _COLUMNS)
    lines += [header, "─" * len(header)]
    rows = result["files"] + [{"file": "TOTAL", **result["total"]}]
    for row in rows:
        if row["file"] == "TOTAL":
            lines.append("─" * len(header))
        rescues = f"{row['rescues']}/{row['finals']}"
        cells = [rescues if k == "rescues" else _cell(row, k, f) for k, _, f in _COLUMNS]
        lines.append(row["file"].ljust(width) + "".join(f"{c:>11}" for c in cells))
    if baseline:
        b, n = baseline["total"], result["total"]
        lines.append(f"\nComparé à {baseline['meta'].get('git')} ({baseline['meta'].get('date')}) :")
        for key, label, _ in _COLUMNS:
            if key == "rescues" or b.get(key) is None or n.get(key) is None:
                continue
            delta = n[key] - b[key]
            if key in ("wer", "cer"):
                lines.append(f"  {label:<10} {b[key]:.1%} → {n[key]:.1%} ({delta * 100:+.1f} pt)")
            elif key == "rtf":
                lines.append(f"  {label:<10} {b[key]:.2f} → {n[key]:.2f} ({delta:+.2f})")
            else:
                lines.append(f"  {label:<10} {b[key]:.0f} → {n[key]:.0f} ms ({delta:+.0f})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m benji.bench", description=__doc__.split("\n\n")[0])
    parser.add_argument("corpus", nargs="?", type=Path,
                        help="dossier de paires .wav/.txt (défaut : données utilisateur/bench)")
    parser.add_argument("--final-engine", choices=["hybrid", "whisper", "parakeet"],
                        help="moteur de la passe finale (défaut : celui de STTConfig)")
    parser.add_argument("--diarization", action="store_true",
                        help="étiqueter les locuteurs (coût réaliste, sans effet sur le WER)")
    parser.add_argument("--save", type=Path, help="écrire le résultat en JSON (sans texte)")
    parser.add_argument("--baseline", type=Path, help="résultat JSON d'une mesure précédente")
    parser.add_argument("--show-text", action="store_true",
                        help="afficher référence et hypothèse (terminal seulement)")
    args = parser.parse_args(argv)

    from benji import paths
    from benji.logging_config import setup_logging

    setup_logging()
    corpus = args.corpus or paths.data_dir() / "bench"
    if not corpus.is_dir():
        print(f"Corpus introuvable : {corpus}", file=sys.stderr)
        return 2
    stt = STTConfig(diarization=args.diarization, llm_correction=False,
                    # Portillon fermé : rien de ce qui est transcrit n'est écrit.
                    confirm_before_saving=True, glossary=False)
    if args.final_engine:
        stt = replace(stt, final_engine=args.final_engine)
    try:
        result = run_bench(corpus, stt, VADConfig(), args.show_text)
    except BenchError as e:
        print(e, file=sys.stderr)
        return 2
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    print(render(result, baseline))
    if args.save:
        args.save.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(f"\nRésultat écrit dans {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
