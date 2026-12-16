"""Sonde du process tap : joue une tonalité et vérifie qu'on la recapte.

Le son capté reste en mémoire ; seules des mesures sont affichées.
"""

import math
import struct
import subprocess
import sys
import tempfile
import time
import wave

import benji_tap
import numpy as np

RATE, FREQ, SECONDS = 48_000, 1_000.0, 2.0


def main() -> int:
    if not benji_tap.supported():
        print("process taps indisponibles (macOS 14.2 minimum)")
        return 2
    tap = benji_tap.SystemTap(16_000)
    t0 = time.perf_counter()
    if not tap.start():
        print("échec :", tap.last_error)
        return 2
    print(f"démarrage      {(time.perf_counter() - t0) * 1e3:.0f} ms, source {tap.source_rate} Hz")

    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        with wave.open(f.name, "wb") as w:
            w.setparams((1, 2, RATE, 0, "NONE", ""))
            w.writeframes(b"".join(
                struct.pack("<h", int(3000 * math.sin(2 * math.pi * FREQ * i / RATE)))
                for i in range(int(RATE * SECONDS))
            ))
        player = subprocess.Popen(["afplay", f.name])
        chunks, t0 = [], time.perf_counter()
        while time.perf_counter() - t0 < SECONDS + 1.0:
            time.sleep(0.032)
            chunks.append(tap.read(tap.available))
        player.wait()
    elapsed = time.perf_counter() - t0
    tap.stop()

    audio = np.concatenate(chunks)
    print(f"reçu           {len(audio) / 16_000:.2f} s en {elapsed:.2f} s, "
          f"{tap.callbacks} callbacks, {tap.overruns} débordement(s)")
    print(f"callback max   {tap.max_callback_us:.0f} µs")
    print(f"crête          {tap.peak:.4f}")
    if tap.peak == 0:
        print("SILENCE : autorisation « Enregistrement audio du système » probablement absente")
        return 1
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    found = np.fft.rfftfreq(len(audio), 1 / 16_000)[spectrum.argmax()]
    print(f"fréquence      {found:.0f} Hz (attendu {FREQ:.0f})")
    return 0 if abs(found - FREQ) < 5 else 1


if __name__ == "__main__":
    sys.exit(main())
