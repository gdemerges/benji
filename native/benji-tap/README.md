# benji-tap (prototype)

Audio système macOS via *process tap* Core Audio (14.2+), sans BlackHole.
**Optionnel** : `benji/audio/system_capture.py` l'utilise s'il est installé, sinon
Benji garde le pilote de boucle. `release.yml` le
compile et l'embarque dans le DMG ; `uv sync` ne l'installe pas.

`SystemTap` a la surface de `SystemAudioCapture` (`start()`, `stop()`,
`ring.read(n)`) : `AudioMixer` l'accepte tel quel.

```sh
cargo test                                # anneau et ré-échantillonnage
uvx maturin build --release               # wheel abi3 dans target/wheels/
uv run --no-sync --with target/wheels/*.whl python probe.py   # joue 2 s de 1 kHz
# depuis la racine : uv run --with native/benji-tap/target/wheels/*.whl benji
```

## À savoir

- **Autorisation refusée = silence, sans erreur.** Seul indice : `peak` reste à 0,
  comme quand rien ne joue. Lancé depuis un terminal, c'est le terminal qui porte
  l'autorisation ; dans l'app, `NSAudioCaptureUsageDescription` (`packaging/benji.spec`).
- Le tap est global : il prend **toutes** les apps, musique et notifications comprises.
- Changer de sortie en cours de capture est sans effet : le tap reste à 48 kHz
  (mesuré : AirPods, haut-parleurs, micro AirPods ouvert à 24 kHz, sortie à 44,1 kHz).
- Le niveau capté ne dépend pas du volume de sortie.
- Les fonctions de tap sont résolues par `dlsym` pour que le module se charge
  aussi avant 14.2 ; `supported()` répond alors `False` (non testé sur un tel macOS).

## Pas encore vérifié

- App installée depuis le DMG : demande d'autorisation, runtime durci.
- Dérive d'horloge avec un vrai micro sur une longue réunion.
