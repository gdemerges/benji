"""« Garder cette réunion ? » — posée juste avant que l'attente ne disparaisse.

Rien n'est écrit sans accord (cf. benji/recording.py), et ça ne change pas. Mais
un accord qu'on oublie de donner n'est pas un refus : le bandeau du Live se
rate, et le mode sous-titres n'en a pas. Des heures de transcription partaient
ainsi à la fermeture, sans un mot. Benji demande donc, une fois, au moment où
c'est encore possible.
"""

from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox


def _message(count: int, since: datetime, closing: bool) -> str:
    phrases = "1 phrase a été transcrite" if count == 1 else f"{count} phrases ont été transcrites"
    end = "à la fermeture de Benji" if closing else "au passage à la réunion suivante"
    return (
        f"{phrases} depuis {since:%H:%M}, et rien n'est encore enregistré. "
        f"Sans votre accord, tout disparaît {end}."
    )


def ask_keep(count: int, since: datetime, *, closing: bool, parent=None) -> bool:
    """Vrai seulement sur un accord explicite."""
    box = QMessageBox(parent)
    box.setWindowTitle("Benji")
    box.setIcon(QMessageBox.Icon.Question)
    box.setText("Garder cette réunion ?")
    box.setInformativeText(_message(count, since, closing))
    keep = box.addButton("Enregistrer", QMessageBox.ButtonRole.AcceptRole)
    # Rôle « destructif » et non « refus » : Qt n'en fait pas la touche Échap.
    # Une réunion ne se perd pas sur une touche de trop, il faut choisir.
    box.addButton("Ne pas garder", QMessageBox.ButtonRole.DestructiveRole)
    box.setDefaultButton(keep)
    # App « accessory », sans icône de Dock : derrière une autre fenêtre, la
    # question passerait inaperçue et Benji semblerait refuser de quitter.
    box.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
    box.show()
    box.raise_()
    box.activateWindow()
    box.exec()
    return box.clickedButton() is keep
