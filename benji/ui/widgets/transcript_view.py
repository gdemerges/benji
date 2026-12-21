"""Transcript figé, composé exactement comme le direct.

L'archive et le live partagent `ChatItem`, donc la même ligne de temps, les
mêmes tiges de locuteur et la même face à lire. Rouvrir une réunion d'il y a
trois semaines doit donner la même page que celle qu'on regardait pendant
qu'elle se disait — c'est ce qui fait qu'un historique se lit au lieu de se
consulter.

Là où `LiveTab` groupe au fil de l'eau (il ne connaît pas la suite), cette vue
groupe un lot d'entrées d'un coup ; les règles de regroupement sont les mêmes :
un en-tête quand le locuteur change ou après un long silence, une heure quand la
minute change.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMenu,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from benji import clock, meetings
from benji.ui.style import FONT_UI, current_theme
from benji.ui.widgets.chat_item import ChatItem

_MAX_CONTENT_WIDTH = 720
_GROUP_GAP = timedelta(minutes=3)


def _parse_ts(entry: dict) -> datetime | None:
    try:
        return clock.parse(entry["timestamp"])
    except (KeyError, TypeError, ValueError):
        return None


class TranscriptView(QWidget):
    """Colonne scrollable de prises de parole, ou un mot quand il n'y a rien.

    Clic droit sur une phrase : la corriger ou la supprimer. La vue ne touche à
    rien elle-même, elle rend l'entrée visée à la fenêtre qui la porte.
    """

    correct_requested = Signal(object)
    delete_requested = Signal(object)
    speaker_clicked = Signal(str)

    def __init__(self, empty_text: str = "Rien n'a encore été dit.", parent=None):
        super().__init__(parent)
        self._items: list[ChatItem] = []
        self._rows: list[dict] = []  # l'entrée de chaque item, même ordre

        self.empty = QLabel(empty_text)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setWordWrap(True)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        viewport = QWidget()
        outer = QHBoxLayout(viewport)
        outer.setContentsMargins(4, 8, 4, 16)
        outer.setSpacing(0)

        self.content = QWidget()
        self.content.setMaximumWidth(_MAX_CONTENT_WIDTH)
        self.content.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(0)
        outer.addWidget(self.content, 8)
        outer.addStretch(1)
        self.content_layout.addStretch(1)

        self.scroll.setWidget(viewport)
        # Sans ça, Qt peint le fond de base sous le viewport : un panneau gris
        # apparaît derrière le transcript, et la page se met à ressembler à une
        # carte posée sur le papier au lieu d'être la page elle-même.
        self.scroll.setAutoFillBackground(False)
        self.scroll.viewport().setAutoFillBackground(False)
        viewport.setAutoFillBackground(False)
        viewport.setStyleSheet("background: transparent;")
        self.content.setStyleSheet("background: transparent;")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(self.empty, 1)
        root.addWidget(self.scroll, 1)

        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._open_context_menu)

        self.apply_theme()
        self.set_entries([])

    def set_entries(self, entries: list[dict],
                    speaker_names: dict[str, str] | None = None,
                    marks: list | None = None) -> None:
        """Recompose entièrement la vue à partir d'entrées d'historique."""
        self._clear()
        rows = [e for e in entries if e.get("text", "").strip()]
        rows.sort(key=lambda e: _parse_ts(e) or clock.EARLIEST)

        self.empty.setVisible(not rows)
        self.scroll.setVisible(bool(rows))
        if not rows:
            return

        # Les moments marqués sont portés par la réunion, pas par les entrées :
        # marquer ne doit pas réécrire un historique append-only.
        marked = meetings.marked_indices(rows, marks or [])

        last_speaker: str | None = None
        last_time: datetime | None = None
        last_minute: str | None = None
        for entry in rows:
            ts = _parse_ts(entry) or clock.EARLIEST
            raw_speaker = entry.get("speaker")
            # Le nom donné est un **affichage** : passé comme étiquette, il
            # changeait la couleur du locuteur au moment où on le nommait.
            name = None
            if raw_speaker and speaker_names and speaker_names.get(raw_speaker, "").strip():
                name = speaker_names[raw_speaker].strip()

            new_group = (
                last_time is None
                or raw_speaker != last_speaker
                or (ts - last_time) > _GROUP_GAP
            )
            minute = ts.strftime("%H:%M")
            show_ts = new_group and minute != last_minute
            if show_ts:
                last_minute = minute

            item = ChatItem(entry["text"].strip(), ts=ts, speaker=raw_speaker,
                            show_header=new_group, show_ts=show_ts, name=name)
            if len(self._items) in marked:
                item.set_marked(True)
            self.content_layout.insertWidget(self.content_layout.count() - 1, item)
            if raw_speaker:
                item.speaker_clicked.connect(self.speaker_clicked)
            # Le libellé, sélectionnable, a son propre menu (en anglais) qui
            # masquait celui-ci : on laisse passer l'événement.
            item.text_label.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
            self._items.append(item)
            self._rows.append(entry)
            last_speaker = raw_speaker
            last_time = ts

    def entry_at(self, pos) -> dict | None:
        """L'entrée d'historique sous un point de la vue."""
        widget = self.childAt(pos)
        while widget is not None and widget is not self:
            if isinstance(widget, ChatItem):
                return self._rows[self._items.index(widget)]
            widget = widget.parentWidget()
        return None

    def build_context_menu(self, pos) -> QMenu | None:
        entry = self.entry_at(pos)
        if entry is None:
            return None
        menu = QMenu(self)
        selection = next(
            (i.text_label.selectedText() for i in self._items if i.text_label.hasSelectedText()),
            "",
        )
        if selection:
            menu.addAction("Copier la sélection",
                           lambda: QGuiApplication.clipboard().setText(selection))
            menu.addSeparator()
        menu.addAction("Corriger cette phrase…", lambda: self.correct_requested.emit(entry))
        menu.addAction("Supprimer cette phrase…", lambda: self.delete_requested.emit(entry))
        return menu

    def _open_context_menu(self, pos) -> None:
        menu = self.build_context_menu(pos)
        if menu is not None:
            menu.exec(self.mapToGlobal(pos))

    def scroll_position(self) -> int:
        return self.scroll.verticalScrollBar().value()

    def restore_scroll(self, value: int) -> None:
        """Après une recomposition : la hauteur n'est connue qu'au layout suivant."""
        QTimer.singleShot(0, lambda: self.scroll.verticalScrollBar().setValue(value))

    def plain_text(self) -> str:
        """Le texte affiché, à plat — pratique pour les tests et l'accessibilité."""
        return "\n".join(item._text for item in self._items)

    def _clear(self) -> None:
        for item in self._items:
            item.setParent(None)
            item.deleteLater()
        self._items = []
        self._rows = []

    def apply_theme(self) -> None:
        t = current_theme()
        self.setStyleSheet("QScrollArea, TranscriptView { background: transparent; border: none; }")
        self.empty.setStyleSheet(
            f"font-family: {FONT_UI}; font-size: 13px; "
            f"color: rgba({t.ink_faint.red()},{t.ink_faint.green()},"
            f"{t.ink_faint.blue()},{t.ink_faint.alpha()}); background: transparent;"
        )
        for item in self._items:
            item.apply_theme()
