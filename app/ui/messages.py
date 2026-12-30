"""Standard dialogs with application-language buttons."""
from PySide6.QtWidgets import QMessageBox as QtMessageBox


class QMessageBox(QtMessageBox):
    @classmethod
    def _show(cls, parent, title, text, icon, buttons):
        box = cls(icon, title, text, buttons, parent)
        for button, key in ((cls.StandardButton.Yes, "예"), (cls.StandardButton.No, "아니요"),
                            (cls.StandardButton.Ok, "확인")):
            if buttons & button:
                box.button(button).setText(parent._tr(key))
        box.setDefaultButton(cls.StandardButton.Yes if buttons & cls.StandardButton.Yes else cls.StandardButton.Ok)
        return cls.StandardButton(box.exec())

    @classmethod
    def question(cls, parent, title, text):
        return cls._show(parent, title, text, cls.Icon.Question, cls.StandardButton.Yes | cls.StandardButton.No)

    @classmethod
    def warning(cls, parent, title, text):
        return cls._show(parent, title, text, cls.Icon.Warning, cls.StandardButton.Ok)

    @classmethod
    def information(cls, parent, title, text):
        return cls._show(parent, title, text, cls.Icon.Information, cls.StandardButton.Ok)
