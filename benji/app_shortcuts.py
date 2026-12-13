"""Raccourcis clavier : globaux (hors focus) et locaux (sur l'overlay).

Mixin de `BenjiApplication` (cf. `benji/app.py`). Un geste fait par raccourci
global l'est hors de la vue : il est toujours confirmé par une bulle du tray.
"""

from __future__ import annotations

from PySide6.QtGui import QKeySequence, QShortcut


class ShortcutsMixin:
    def _install_global_hotkeys(self) -> None:
        """Raccourcis actifs même quand Benji n'a pas le focus.

        C'est le seul chemin praticable pour couper le micro en pleine visio :
        les `QShortcut` ci-dessous sont posés sur l'overlay et ne répondent que
        si Benji est au premier plan — jamais le cas quand Teams est en plein
        écran, c'est-à-dire exactement quand on en a besoin.
        """
        if not (self.cfg.ui.global_hotkey_pause or self.cfg.ui.global_hotkey_mark):
            return
        from benji.hotkeys import build_hotkeys

        self.global_hotkeys = build_hotkeys()
        if self.cfg.ui.global_hotkey_pause:
            self.global_hotkeys.register(
                self.cfg.ui.global_hotkey_pause, self._toggle_pause_notified
            )
        if self.cfg.ui.global_hotkey_mark:
            self.global_hotkeys.register(
                self.cfg.ui.global_hotkey_mark, self._mark_moment_notified
            )

    def _mark_moment_notified(self) -> None:
        """Marque un moment et le **dit** — même règle que la pause : un geste
        posé hors de la vue doit se voir confirmé, sinon on ne sait pas s'il a
        porté et on le refait trois fois."""
        marked = self._mark_moment()
        if self.tray is not None:
            from PySide6.QtWidgets import QSystemTrayIcon

            self.tray.showMessage(
                "Benji",
                "Moment marqué" if marked else "Rien à marquer pour l'instant",
                QSystemTrayIcon.MessageIcon.Information,
                2000,
            )

    def _toggle_pause_notified(self) -> None:
        """Bascule la pause et le **dit** — un raccourci global agit hors de la vue.

        Depuis une visio en plein écran, l'utilisateur ne voit ni le tray ni la
        fenêtre : sans notification, il ne saurait pas si sa frappe a porté, et
        croire le micro coupé alors qu'il ne l'est pas est le pire des états.
        """
        paused = self.toggle_pause()
        if self.tray is not None:
            from PySide6.QtWidgets import QSystemTrayIcon

            self.tray.showMessage(
                "Benji",
                "Micro suspendu" if paused else "Micro rétabli",
                QSystemTrayIcon.MessageIcon.Information,
                2000,
            )

    def _add_shortcut(self, keys: str, slot) -> None:
        sc = QShortcut(QKeySequence(keys), self.overlay)
        sc.activated.connect(slot)
        self._shortcuts.append(sc)

    @staticmethod
    def _toggle(window) -> None:
        window.show() if window.isHidden() else window.hide()
