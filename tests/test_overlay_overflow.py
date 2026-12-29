import unittest

from PySide6.QtGui import QPainter, QPicture
from PySide6.QtWidgets import QApplication

from app.overlay import TranslationOverlayWindow
from app.renderer import RenderedBlock


class OverflowTests(unittest.TestCase):
    def test_horizontal_overflow_fits_and_outlines_only_outside_background(self):
        app = QApplication.instance() or QApplication([])
        window = TranslationOverlayWindow()
        window.resize(300, 120)
        window._dpr = 1
        window._allow_font_overflow = True
        window._text_font = (False, 10, 24)
        draws = []

        class Recorder(QPainter):
            def drawText(self, box, flags, text):
                draws.append((box, self.boundingRect(box, flags, text), text))

        for count in (1, 60, 200, 1000):
            block = RenderedBlock((100, 35, 200, 85), "src", "word " * count,
                                  False, (0, 0, 0), (255, 255, 255))
            window._text_blocks = [block]
            draws.clear()
            picture = QPicture()
            painter = Recorder(picture)
            try:
                window._paint_translation(painter)
            finally:
                painter.end()
            box, bounds, text = draws[-1]
            self.assertTrue(box.contains(bounds), (box, bounds))
            self.assertTrue(window.rect().contains(box))
            self.assertEqual("".join(text.split()), "word" * count)
            self.assertFalse(block.truncated)
            self.assertEqual(len(draws), 1 if count == 1 else 5)

        window.resize(1, 1)
        block.xyxy = (0, 0, 1, 1)
        painter = Recorder(picture)
        try:
            window._paint_translation(painter)
        finally:
            painter.end()
        self.assertTrue(block.truncated)
