"""Historique des transcriptions : un JSONL append-only, découpé en réunions.

Chaque entrée porte l'identifiant de la réunion dans laquelle elle a été dite
(cf. `benji/meetings.py`) ; les entrées écrites avant l'existence des réunions
n'en ont pas et sont regroupées sous `meetings.LEGACY_ID`.

Deux contraintes ont façonné ce module :

- **Confidentialité** — le fichier contient le contenu des réunions. Il est créé
  en 0600 dès l'`os.open` (un write-puis-chmod laisserait une fenêtre où il est
  lisible par tous) et vit dans les données utilisateur, pas dans `~/.cache`.
- **Chemin chaud** — `add()` est appelé pour *chaque* segment final, depuis le
  thread STT ou le thread correcteur. Il ne fait qu'ajouter une ligne, rien de
  proportionnel à la taille du fichier.

**Rien n'est jamais tronqué.** Un plafond de 20 000 entrées effaçait en silence
les réunions les plus anciennes ; l'historique est irreconstructible, et le relire
ne coûte que ~90 ms à 100 000 entrées. Seul un geste de l'utilisateur efface.
"""

import json
import os
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from benji import clock, meetings
from benji.paths import user_path

# Partagé par toutes les instances : le transcripteur ajoute pendant que la
# fenêtre Réunions efface ou corrige. Avec un verrou par instance, une phrase
# ajoutée entre la relecture et l'`os.replace` d'un effacement disparaissait.
_file_lock = threading.Lock()


class TranscriptionHistory:
    def __init__(self, path: Path | None = None):
        self.history_file = path or user_path("history.jsonl")

    # --- écriture ---

    def add(self, text: str, speaker: str | None = None, meeting_id: str | None = None,
            timestamp: datetime | None = None):
        """Ajoute une transcription (optionnellement taguée d'un locuteur).

        `timestamp` : quand la phrase a été dite, si ce n'est pas maintenant —
        le versement de ce qui précédait l'accord de conservation
        (`benji/recording.py`). Une réunion ouverte par cette entrée commence
        alors à cet instant, pas à celui du clic.
        """
        said_at = timestamp or clock.now()
        entry = {
            "timestamp": said_at.isoformat(),
            "text": text,
            "meeting": meeting_id or meetings.current_meeting(started_at=said_at).id,
        }
        if speaker:
            entry["speaker"] = speaker
        line = json.dumps(entry, ensure_ascii=False) + "\n"

        with _file_lock:
            fd = os.open(self.history_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(line)

    # --- lecture ---

    def _iter_entries(self):
        try:
            with open(self.history_file, encoding="utf-8") as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(entry, dict):
                        yield entry
        except OSError:
            return

    def get_recent(self, n: int = 50) -> list[dict]:
        """Les n transcriptions les plus récentes, la plus récente en premier."""
        from collections import deque

        return list(reversed(deque(self._iter_entries(), maxlen=n)))

    def get_since(self, since: datetime) -> list[dict]:
        """Toutes les transcriptions enregistrées depuis un instant donné."""
        entries = []
        for entry in self._iter_entries():
            try:
                if clock.parse(entry["timestamp"]) >= since:
                    entries.append(entry)
            except (KeyError, TypeError, ValueError):
                continue
        return entries

    def get_for_meeting(self, meeting_id: str) -> list[dict]:
        """Transcriptions d'une réunion, dans l'ordre chronologique d'écriture.

        `meetings.LEGACY_ID` renvoie les entrées antérieures aux réunions
        (celles sans champ `meeting`).
        """
        if meeting_id == meetings.LEGACY_ID:
            return [e for e in self._iter_entries() if not e.get("meeting")]
        return [e for e in self._iter_entries() if e.get("meeting") == meeting_id]

    def group_by_meeting(self) -> dict[str, list[dict]]:
        """Toutes les entrées, indexées par réunion, **en une seule lecture**.

        La fenêtre Réunions a besoin du contenu de chaque réunion à la fois (un
        compteur par ligne, et désormais une recherche qui les traverse toutes).
        Appeler `get_for_meeting()` en boucle relisait le fichier entier une fois
        par réunion : à cinquante réunions, cinquante lectures complètes à chaque
        rafraîchissement de la liste.

        Les entrées antérieures à la notion de réunion sont regroupées sous
        `meetings.LEGACY_ID`.
        """
        grouped: dict[str, list[dict]] = {}
        for entry in self._iter_entries():
            grouped.setdefault(entry.get("meeting") or meetings.LEGACY_ID, []).append(entry)
        return grouped

    def has_legacy_entries(self) -> bool:
        return any(not e.get("meeting") for e in self._iter_entries())

    # --- correction et suppression ---

    def _rewrite(self, transform: Callable[[dict], dict | None],
                 drop_unreadable: Callable[[str], bool] = lambda line: False) -> None:
        """Réécrit le fichier entrée par entrée. `None` retire l'entrée.

        Une ligne illisible est **gardée telle quelle** (sauf si
        `drop_unreadable` la désigne) : corriger une phrase ne doit pas faire le
        ménage dans ce qu'on ne sait pas lire. Atomique (tmp + `os.replace`).
        """
        with _file_lock:
            try:
                with open(self.history_file, encoding="utf-8") as f:
                    lines = f.readlines()
            except FileNotFoundError:
                return
            out = []
            for line in lines:
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    entry = None
                if not isinstance(entry, dict):
                    if not drop_unreadable(line):
                        out.append(line)
                    continue
                new = transform(entry)
                if new is entry:
                    out.append(line)
                elif new is not None:
                    out.append(json.dumps(new, ensure_ascii=False) + "\n")
            tmp = self.history_file.with_suffix(".jsonl.tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.writelines(out)
            os.replace(tmp, self.history_file)

    def _replace_entry(self, target: dict, replacement: dict | None) -> bool:
        """Remplace (ou retire) **une** entrée, reconnue par son contenu exact."""
        done = False

        def transform(entry: dict) -> dict | None:
            nonlocal done
            if done or entry != target:
                return entry
            done = True
            return replacement

        self._rewrite(transform)
        return done

    def correct_entry(self, entry: dict, text: str) -> bool:
        """Corrige le texte d'une phrase. Faux si elle n'existe plus, ou si vide."""
        text = text.strip()
        if not text:
            return False
        return self._replace_entry(entry, {**entry, "text": text})

    def delete_entry(self, entry: dict) -> bool:
        """Retire une seule phrase de l'historique. Faux si elle n'existe plus."""
        return self._replace_entry(entry, None)

    def clear(self, meeting_id: str | None = None):
        """Efface tout l'historique, ou seulement celui d'une réunion."""
        if meeting_id is None:
            with _file_lock:
                self.history_file.unlink(missing_ok=True)
            return
        if meeting_id == meetings.LEGACY_ID:
            self._rewrite(lambda e: e if e.get("meeting") else None)
            return
        self._rewrite(
            lambda e: None if e.get("meeting") == meeting_id else e,
            # Une ligne abîmée qui porte l'identifiant de la réunion en contient
            # le texte : « effacer définitivement » l'emporte aussi.
            drop_unreadable=lambda line: meeting_id in line,
        )
