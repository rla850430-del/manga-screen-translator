"""Tests for automatic per-frame comic vs. document mode selection (A-3)."""
from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.config import AUTO_DETECTION_MODE, AppConfig, DETECTION_MODES, SOURCE_LANGUAGES
from app.localization import localize, retranslate_ui_text
from app.ocr.common import DetectedBlock
from app.ocr.factory import OCRFactory
from app.ocr.mode_selector import (
    ModeChoice,
    _LineCandidate,
    _group_line_stacks,
    _measure_spacing_regularity,
    choose_document_mode,
)
from app.pipeline import TranslationPipeline
from app.ui.presets import builtin_presets


def _make_horizontal_document(h: int = 1440, w: int = 1008, *, dark: bool = False) -> np.ndarray:
    bg, fg = (24, 236) if dark else (245, 22)
    img = np.full((h, w, 3), bg, dtype=np.uint8)
    for i in range(10):
        y = 220 + i * 44
        cv2.putText(
            img,
            "Small horizontal document text with even spacing and steady size.",
            (85, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.76,
            (fg, fg, fg),
            2,
            cv2.LINE_AA,
        )
    return img


def _make_card_with_artwork_and_furigana(h: int = 620, w: int = 440) -> np.ndarray:
    img = np.full((h, w, 3), (225, 232, 236), dtype=np.uint8)
    # Top half artwork
    cv2.rectangle(img, (28, 30), (412, 330), (75, 95, 135), -1)
    cv2.circle(img, (220, 180), 95, (190, 150, 110), -1)
    cv2.rectangle(img, (120, 120), (320, 260), (50, 60, 80), 3)
    # Bottom description box with 7 small lines + furigana above characters
    cv2.rectangle(img, (30, 365), (410, 585), (240, 238, 230), -1)
    cv2.rectangle(img, (30, 365), (410, 585), (45, 45, 50), 2)
    for row in range(7):
        y = 392 + row * 28
        cols = 28 if row < 6 else 12
        for col in range(cols):
            x = 42 + col * 12
            cv2.rectangle(img, (x + 1, y + 1), (x + 9, y + 10), (25, 25, 25), 1)
            cv2.line(img, (x + 1, y + 5), (x + 9, y + 5), (25, 25, 25), 1)
            if col % 2 == 0:
                cv2.rectangle(img, (x + 2, y - 5), (x + 8, y - 2), (35, 35, 35), 1)
    return img


def _make_comic_speech_bubbles(h: int = 1440, w: int = 1008) -> np.ndarray:
    img = np.full((h, w, 3), 232, dtype=np.uint8)
    cv2.rectangle(img, (30, 30), (978, 690), (20, 20, 20), 4)
    cv2.rectangle(img, (30, 720), (978, 1410), (20, 20, 20), 4)
    for cx, cy, ax, ay in ((260, 340, 145, 240), (740, 370, 155, 260), (500, 1060, 180, 270)):
        cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, (20, 20, 20), 4)
        for col_dx in (-48, 36):
            for r in range(3):
                cv2.putText(
                    img, "A", (cx + col_dx - 25, cy - 75 + r * 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.8, (15, 15, 15), 5, cv2.LINE_AA,
                )
    return img


def _make_dense_vertical_columns(h: int = 1440, w: int = 1008, *, stagger: bool = False) -> np.ndarray:
    img = np.full((h, w, 3), 245, dtype=np.uint8)
    for col in range(14):
        x = 90 + col * 58
        y_offset = (col % 3) * 12 if stagger else 0
        for row in range(28):
            y = 120 + y_offset + row * 32
            cv2.rectangle(img, (x + 2, y + 2), (x + 24, y + 26), (20, 20, 20), 2)
            cv2.line(img, (x + 4, y + 14), (x + 22, y + 14), (20, 20, 20), 2)
            cv2.line(img, (x + 13, y + 4), (x + 13, y + 24), (20, 20, 20), 2)
    return img


def _draw_synthetic_glyph_row(
    img: np.ndarray,
    x: int,
    y: int,
    char_w: int,
    char_h: int,
    step_x: int,
    n_chars: int,
    color: tuple[int, int, int] = (28, 28, 30),
    *,
    furigana_every: int = 0,
    gap_indices: set[int] | None = None,
    short_indices: set[int] | None = None,
    jitter_x: bool = False,
) -> None:
    gap_indices = gap_indices or set()
    short_indices = short_indices or set()
    cx = x
    for c in range(n_chars):
        cw = max(4, char_w - (c % 3)) if jitter_x else char_w
        advance = (cw + 2) if jitter_x else step_x
        if c not in gap_indices:
            ch = max(3, int(round(char_h * 0.55))) if c in short_indices else char_h
            cy = y + (char_h - ch)
            cv2.rectangle(img, (cx, cy), (cx + cw - 1, cy + ch - 1), color, 1)
            if ch >= 6:
                cv2.line(img, (cx, cy + ch // 2), (cx + cw - 1, cy + ch // 2), color, 1)
            if cw >= 6 and (c % 2 == 0):
                cv2.line(img, (cx + cw // 2, cy), (cx + cw // 2, cy + ch - 1), color, 1)
            if furigana_every and (c % furigana_every == 0) and c not in short_indices:
                fh = max(2, int(round(char_h * 0.38)))
                fy = max(0, y - fh - 1)
                cv2.rectangle(img, (cx + 1, fy), (cx + max(2, cw - 2), fy + fh), color, 1)
        cx += advance


def _make_card_with_split_lines(h: int = 652, w: int = 447) -> np.ndarray:
    img = np.full((h, w, 3), (220, 225, 232), dtype=np.uint8)
    cv2.rectangle(img, (25, 30), (422, 380), (70, 95, 130), -1)
    cv2.rectangle(img, (25, 405), (422, 620), (242, 238, 228), -1)
    cv2.rectangle(img, (25, 405), (422, 620), (40, 40, 45), 2)
    gap_sets = [
        {10, 11, 12},
        {14, 15, 16},
        {7, 8, 9, 18, 19, 20},
        {16, 17, 18},
        set(),
        {8, 9, 10, 19, 20, 21},
        {13, 14, 15},
    ]
    for row in range(7):
        y = 425 + row * 24
        n_chars = 32 if row < 6 else 22
        _draw_synthetic_glyph_row(
            img, 38, y, char_w=8, char_h=10, step_x=11, n_chars=n_chars,
            gap_indices=gap_sets[row],
        )
    return img


def _make_fanart_card_small_text(h: int = 1058, w: int = 752) -> np.ndarray:
    img = np.full((h, w, 3), (210, 215, 225), dtype=np.uint8)
    cv2.rectangle(img, (40, 45), (712, 660), (85, 110, 150), -1)
    cv2.circle(img, (376, 350), 170, (200, 160, 130), -1)
    cv2.rectangle(img, (44, 700), (708, 1015), (236, 232, 224), -1)
    cv2.rectangle(img, (44, 700), (708, 1015), (45, 45, 50), 3)
    for row in range(9):
        y = 725 + row * 28
        n_chars = 44 if row < 8 else 24
        gaps = {13, 14, 15} if row % 2 == 0 else {25, 26, 27}
        shorts = {i for i in range(n_chars) if i % 3 == 1}
        _draw_synthetic_glyph_row(
            img, 62, y, char_w=10, char_h=12, step_x=14, n_chars=n_chars,
            color=(72, 72, 76), furigana_every=(3 if row in (1, 4, 7) else 0),
            gap_indices=gaps, short_indices=shorts,
        )
    return img


def _make_article_with_paragraph_breaks(h: int = 1080, w: int = 1920) -> np.ndarray:
    img = np.full((h, w, 3), (252, 252, 252), dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (w, 85), (235, 238, 242), -1)
    cv2.rectangle(img, (1280, 110), (1860, 990), (242, 244, 246), -1)
    char_h = 13
    mults = [1.4, 3.75, 1.4, 2.4, 1.4]
    y = 180
    ys = [y]
    for m in mults:
        y += int(round(m * char_h))
        ys.append(y)
    for idx, yy in enumerate(ys):
        n_chars = 48 if idx % 2 == 0 else 40
        shorts = {i for i in range(n_chars) if i % 3 == 0}
        _draw_synthetic_glyph_row(
            img, 320, yy, char_w=12, char_h=char_h, step_x=14, n_chars=n_chars,
            color=(82, 82, 82), short_indices=shorts, jitter_x=True,
        )
    return img


def _make_article_with_bimodal_spacing(h: int = 900, w: int = 1200) -> np.ndarray:
    img = np.full((h, w, 3), (250, 250, 250), dtype=np.uint8)
    char_h = 14
    mults = [3.78, 1.78, 2.67, 1.67, 4.44, 1.67, 2.78, 1.67, 2.78]
    cur = 70
    ys = [cur]
    for m in mults:
        cur += int(round(m * (char_h + 1)))
        ys.append(cur)
    for y in ys:
        _draw_synthetic_glyph_row(
            img, 120, y, char_w=12, char_h=char_h, step_x=15, n_chars=48,
            color=(38, 38, 38), jitter_x=True,
        )
    return img


def _make_dense_vertical_columns_tight(h: int = 1440, w: int = 1008, *, col_step: int = 38, row_step: int = 30) -> np.ndarray:
    img = np.full((h, w, 3), 248, dtype=np.uint8)
    cols = max(12, (w - 220) // col_step)
    rows = max(24, (h - 220) // row_step)
    for col in range(cols):
        x = 110 + col * col_step
        for row in range(rows):
            y = 100 + row * row_step
            cv2.rectangle(img, (x, y), (x + 22, y + 24), (20, 20, 20), 2)
            cv2.line(img, (x + 3, y + 12), (x + 19, y + 12), (20, 20, 20), 2)
            cv2.line(img, (x + 11, y + 3), (x + 11, y + 21), (20, 20, 20), 2)
    return img


def _make_manga_vertical_dominant_with_small_horiz_box(h: int = 1440, w: int = 1008) -> np.ndarray:
    img = np.full((h, w, 3), 240, dtype=np.uint8)
    for bx, by in ((100, 80), (420, 80), (720, 80), (100, 560), (540, 560), (120, 1020)):
        cv2.rectangle(img, (bx - 20, by - 20), (bx + 230, by + 390), (255, 255, 255), -1)
        cv2.rectangle(img, (bx - 20, by - 20), (bx + 230, by + 390), (20, 20, 20), 3)
        for col in range(5):
            x = bx + col * 42
            for row in range(11):
                y = by + row * 32
                cv2.rectangle(img, (x, y), (x + 22, y + 24), (20, 20, 20), 2)
                cv2.line(img, (x + 11, y + 2), (x + 11, y + 22), (20, 20, 20), 2)
    cv2.rectangle(img, (540, 1080), (880, 1260), (252, 252, 252), -1)
    for row in range(5):
        _draw_synthetic_glyph_row(img, 560, 1105 + row * 28, char_w=12, char_h=14, step_x=15, n_chars=18)
    return img


def _make_manga_irregular_horizontal_captions(h: int = 1440, w: int = 1008) -> np.ndarray:
    img = np.full((h, w, 3), 240, dtype=np.uint8)
    char_h = 24
    ys = [200]
    for m in (1.15, 2.10, 3.40, 1.55, 2.95, 1.25):
        ys.append(ys[-1] + int(round(m * char_h)))
    for y in ys:
        _draw_synthetic_glyph_row(img, 200, y, char_w=20, char_h=char_h, step_x=24, n_chars=22, jitter_x=True)
    return img


def _make_screentone_manga(h: int = 1440, w: int = 1008) -> np.ndarray:
    img = np.full((h, w, 3), 235, dtype=np.uint8)
    img[::5, ::5] = 40
    img[1::5, ::5] = 40
    img[::5, 1::5] = 40
    img[1::5, 1::5] = 40
    for y in (30, 380, 730, 1080, 1410):
        cv2.line(img, (30, y), (978, y), (15, 15, 15), 5)
    for cx, cy in ((260, 200), (740, 550), (300, 900)):
        cv2.ellipse(img, (cx, cy), (120, 150), 0, 0, 360, (255, 255, 255), -1)
        cv2.ellipse(img, (cx, cy), (120, 150), 0, 0, 360, (20, 20, 20), 3)
        for col in range(3):
            x = cx - 55 + col * 42
            for row in range(6):
                y = cy - 100 + row * 32
                cv2.rectangle(img, (x, y), (x + 20, y + 22), (20, 20, 20), 2)
    return img


def _make_fanart_card_missing_lines(h: int = 1058, w: int = 752) -> np.ndarray:
    """Translucent-box fanart card where 2-3 middle rows drop out, leaving 2x/3x pitch multiples."""
    img = np.full((h, w, 3), (205, 212, 224), dtype=np.uint8)
    cv2.rectangle(img, (40, 45), (712, 640), (80, 105, 145), -1)
    cv2.circle(img, (376, 330), 165, (195, 155, 125), -1)
    cv2.rectangle(img, (44, 670), (708, 1020), (226, 224, 218), -1)
    cv2.rectangle(img, (44, 670), (708, 1020), (50, 50, 55), 3)
    # 7 visible lines on a 12-row uniform pitch grid (rows 0, 1, 2, 3, 5, 8, 11 -> gaps 1,1,1,2,3,3)
    char_h = 13
    base_pitch = 16  # ~1.25 * char_h
    for slot in (0, 1, 2, 3, 5, 8, 11):
        y = 700 + slot * base_pitch
        _draw_synthetic_glyph_row(
            img, 140, y, char_w=10, char_h=char_h, step_x=13, n_chars=30,
            color=(65, 65, 70),
        )
    return img


def _make_dense_english_article(h: int = 1080, w: int = 1920) -> np.ndarray:
    """1080p dense English article with tight ~1.0x pitch (ascenders/descenders) and paragraph gaps."""
    img = np.full((h, w, 3), (250, 250, 250), dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (w, 80), (236, 238, 242), -1)
    # Render tight English lines with ascenders & descenders so bbox height ~= line pitch
    lines = [
        (160, "Short lead summary"),
        (256, "The quick brown fox jumps over the lazy dog, paying big bills properly."),
        (288, "Typography with tight leading keeps descenders very close to tall letters."),
        (340, "Another dense paragraph begins right below the spacing gap without borders."),
        (373, "Regular line rhythms stay legible even when lowercase stems fill the box."),
        (405, "Closing lines in a paragraph are naturally shorter."),
        (460, "Final caption block with medium width."),
        (492, "Ending short line."),
    ]
    for y, text in lines:
        cv2.putText(
            img, text, (260, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.92, (28, 28, 30), 2, cv2.LINE_AA,
        )
    return img


class _FakeTranslator:
    def translate_batch(self, texts):
        return [f"tr:{t}" for t in texts]

    def update_settings(self, **settings):
        pass


class _RecordingFactory(OCRFactory):
    """Test factory that records every model creation and per-frame OCR call."""

    def __init__(self) -> None:
        self.created: list[str] = []
        self.calls: list[str] = []

    def create_detector(self, device):
        self.created.append("detector")
        calls = self.calls

        class _Detector:
            def detect(self, bgr_img, source_language, *, refine_text_mask=True):
                calls.append("comic_detect")
                mask = np.zeros(bgr_img.shape[:2], dtype=np.uint8)
                mask[10:70, 20:45] = 255
                poly = np.array([[20, 10], [45, 10], [45, 70], [20, 70]], dtype=np.int32)
                block = DetectedBlock((20, 10, 45, 70), [poly], True, (0, 0, 0), (255, 255, 255))
                return mask, [block]

        return _Detector()

    def create_japanese_recognizer(self, profile, device, prefer_gpu, *, progress, cancelled):
        self.created.append("japanese_comic_ocr")
        calls = self.calls

        class _MangaOCR:
            def recognize_blocks(self, bgr_img, blocks):
                calls.append("comic_ocr")
                for b in blocks:
                    b.text = "comic_jp"
                return blocks

            def reset_comic_timings(self):
                pass

            def get_comic_timings(self):
                return {"ocr_hayai": 1}

        return _MangaOCR()

    def create_multilingual_recognizer(
        self, source_language, *, comic, fast_detection, profile, prefer_gpu, progress, cancelled,
    ):
        kind = "comic_multi_ocr" if comic else "screen_ocr"
        self.created.append(kind)
        calls = self.calls

        class _RapidOCR:
            def __init__(self):
                self.general_gpu_active = False

            def recognize_blocks(self, bgr_img, blocks):
                calls.append("comic_ocr")
                for b in blocks:
                    b.text = "comic_multi"
                return blocks

            def detect_and_recognize_general(self, bgr_img):
                calls.append("screen_ocr")
                mask = np.zeros(bgr_img.shape[:2], dtype=np.uint8)
                mask[20:40, 10:120] = 255
                poly = np.array([[10, 20], [120, 20], [120, 40], [10, 40]], dtype=np.int32)
                block = DetectedBlock((10, 20, 120, 40), [poly], False, (0, 0, 0), (255, 255, 255))
                block.text = "screen_text"
                return mask, [block]

            def reset_comic_timings(self):
                pass

            def get_comic_timings(self):
                return {"ocr_multi": 1}

        return _RapidOCR()

    def create_restorer(self, device):
        self.created.append("restorer")

        class _Restorer:
            def inpaint(self, bgr_img, mask, *, dilate_px, roi_padding):
                return bgr_img.copy(), mask

        return _Restorer()


def _log_frame(scale, count, kind, pitch, size=13):
    font = ImageFont.truetype("consola.ttf", round(size * scale))
    img = Image.new("L", (round(760 * scale), round(560 * scale)), 255)
    draw = ImageDraw.Draw(img)
    for i in range(count):
        message = ("Loading resource from local cache", "Connection established successfully",
                   "Waiting for response from server")[i % 3 if kind == 2 else 0]
        line = f"[12:34:{i if kind else 0:02}] INFO worker {i if kind == 1 else 0:02} - {message}"
        draw.text((round(15 * scale), round((10 + i * pitch) * scale)), line, font=font, fill=0)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_GRAY2BGR)


class ModeSelectorTests(unittest.TestCase):
    def test_fixed_width_logs(self):
        for scale in (1, 1.25, 1.5):
            for pitch in (14, 15):
                for count in (8, 15, 23, 35):
                    for kind in range(3):
                        frame = _log_frame(scale, count, kind, pitch)
                        for dark in (False, True):
                            with self.subTest(scale=scale, pitch=pitch, count=count, kind=kind, dark=dark):
                                result = choose_document_mode(255 - frame if dark else frame)
                                self.assertTrue(result.document, result)

    def test_widely_spaced_logs(self):
        for size, pitch, scale in ((14, 22, 1), (14, 22, 1.25), (14, 22, 1.5),
                                   (16, 22, 1.5), (16, 28, 1)):
            with self.subTest(size=size, pitch=pitch, scale=scale):
                self.assertTrue(choose_document_mode(_log_frame(scale, 15, 0, pitch, size)).document)

    def test_clipped_log_boundary(self):
        frame = _log_frame(1, 25, 0, 14)
        ink = np.flatnonzero(frame[:, :, 0].min(axis=1) < 128)
        for cropped in (frame[ink[0] + 5:], frame[:ink[-1] - 4]):
            self.assertTrue(choose_document_mode(cropped).document)

    def test_aligned_vertical_novel(self):
        for face, chars, ruby in (
            ("malgun.ttf", "\uac00\ub098\ub2e4\uc774\ub9ac\uae30\ubbf8", "\uac00\ub098"),
            ("msgothic.ttc", "\u65e5\u672c\u8a9e\u306e\u6587\u7ae0\u3092", "\u3042\u3044"),
            ("simsun.ttc", "\u4ed6\u4eec\u6cbf\u7740\u6cb3\u8fb9\u6162", "\u6cb3\u8fb9"),
        ):
            font = ImageFont.truetype(face, 18)
            small = ImageFont.truetype(face, 9)
            for annotate in (False, True):
                img = Image.new("L", (760, 560), 255)
                draw = ImageDraw.Draw(img)
                step = 32 if annotate else 24
                for x in range(40, 725, step):
                    for y in range(20, 520, 21):
                        index = x // step + y // 21
                        draw.text((x, y), chars[index % len(chars)], font=font, fill=0)
                        if annotate and index % 3:
                            draw.text((x + 19, y), ruby[index % 2], font=small, fill=0)
                frame = cv2.cvtColor(np.asarray(img), cv2.COLOR_GRAY2BGR)
                for image in (frame, 255 - frame):
                    with self.subTest(face=face, ruby=annotate, dark=image is not frame):
                        self.assertFalse(choose_document_mode(image).document)

    def test_synthetic_horizontal_document_selects_document(self):
        for dark in (False, True):
            with self.subTest(dark=dark):
                choice = choose_document_mode(_make_horizontal_document(dark=dark))
                self.assertIsInstance(choice, ModeChoice)
                self.assertTrue(choice.document, choice)
                self.assertGreater(choice.score, 0.5)
                self.assertTrue(choice.reason)

    def test_synthetic_card_with_artwork_and_furigana_selects_document(self):
        choice = choose_document_mode(_make_card_with_artwork_and_furigana())
        self.assertTrue(choice.document, choice)
        self.assertGreater(choice.score, 0.5)

    def test_synthetic_comic_bubbles_selects_comic(self):
        choice = choose_document_mode(_make_comic_speech_bubbles())
        self.assertFalse(choice.document, choice)

    def test_synthetic_blank_and_noise_select_comic(self):
        blank = np.full((1440, 1008, 3), 240, dtype=np.uint8)
        choice_blank = choose_document_mode(blank)
        self.assertFalse(choice_blank.document, choice_blank)

        noise = np.random.default_rng(123).integers(0, 256, (1440, 1008, 3), dtype=np.uint8)
        choice_noise = choose_document_mode(noise)
        self.assertFalse(choice_noise.document, choice_noise)

    def test_synthetic_dense_vertical_columns_select_comic(self):
        for stagger in (False, True):
            with self.subTest(stagger=stagger):
                choice = choose_document_mode(_make_dense_vertical_columns(stagger=stagger))
                self.assertFalse(choice.document, choice)

    def test_synthetic_lowres_card_with_split_lines_selects_document(self):
        choice = choose_document_mode(_make_card_with_split_lines())
        self.assertTrue(choice.document, choice)
        self.assertGreater(choice.score, 0.55)

    def test_synthetic_fanart_card_small_text_selects_document(self):
        for name, frame in (
            ("dense_9_rows", _make_fanart_card_small_text()),
            ("missing_rows_harmonic", _make_fanart_card_missing_lines()),
        ):
            with self.subTest(case=name):
                choice = choose_document_mode(frame)
                self.assertTrue(choice.document, (name, choice))
                self.assertGreater(choice.score, 0.55)

    def test_synthetic_articles_with_paragraph_breaks_and_bimodal_spacing(self):
        for name, frame in (
            ("paragraph_breaks_1080p", _make_article_with_paragraph_breaks()),
            ("bimodal_clutter", _make_article_with_bimodal_spacing()),
            ("dense_english_1080p", _make_dense_english_article()),
        ):
            with self.subTest(case=name):
                choice = choose_document_mode(frame)
                self.assertTrue(choice.document, (name, choice))
                self.assertGreater(choice.score, 0.55)

    def test_spacing_regularity_and_duplicate_row_merge_rules(self):
        def _stack_from_pitches(pitches: list[float], h: int = 20) -> list[_LineCandidate]:
            y2 = 100.0
            out = [_LineCandidate(x1=50, y1=int(round(y2 - h)), x2=450, y2=int(round(y2)), ink=800, x_spans=((50, 450),))]
            for mult in pitches:
                y2 += mult * h
                out.append(_LineCandidate(x1=50, y1=int(round(y2 - h)), x2=450, y2=int(round(y2)), ink=800, x_spans=((50, 450),)))
            return out

        for name, pitches in (
            ("fanart_missing_lines", [1.27, 1.27, 1.18, 2.64, 3.64, 3.73]),
            ("en_dense", [2.90, 0.97, 1.59, 1.03, 0.97, 1.66, 0.97]),
            ("ja_dense", [1.38, 3.75, 1.38, 2.38, 1.38]),
            ("ja_clutter", [3.78, 1.78, 2.67, 1.67, 4.44, 1.67, 2.78, 1.67, 2.78]),
        ):
            with self.subTest(regular=name):
                ok, ratio = _measure_spacing_regularity(_stack_from_pitches(pitches), 20.0)
                self.assertTrue(ok, (name, ratio))

        for name, pitches in (
            ("irregular_captions", [1.15, 2.10, 3.40, 1.55, 2.95, 1.25]),
            ("three_same_rest_non_harmonic", [1.20, 1.20, 1.20, 1.65, 2.55, 3.95]),
        ):
            with self.subTest(irregular=name):
                ok, ratio = _measure_spacing_regularity(_stack_from_pitches(pitches), 20.0)
                self.assertFalse(ok, (name, ratio))

        # Vertically split halves of one row (merged height ~= 1 line) merge; tight distinct rows (~2x) do not.
        split_dup = [
            _LineCandidate(x1=50, y1=100, x2=450, y2=114, ink=600, x_spans=((50, 450),)),
            _LineCandidate(x1=50, y1=122, x2=450, y2=129, ink=300, x_spans=((50, 450),)),
            _LineCandidate(x1=50, y1=129, x2=450, y2=136, ink=300, x_spans=((50, 450),)),
        ]
        self.assertEqual(len(_group_line_stacks(split_dup)[0]), 2)

        tight_distinct = [
            _LineCandidate(x1=50, y1=100, x2=450, y2=129, ink=900, x_spans=((50, 450),)),
            _LineCandidate(x1=50, y1=128, x2=450, y2=157, ink=900, x_spans=((50, 450),)),
        ]
        self.assertEqual(len(_group_line_stacks(tight_distinct)[0]), 2)

    def test_synthetic_strict_dense_vertical_manga_guards_select_comic(self):
        for name, frame in (
            ("tight_grid", _make_dense_vertical_columns_tight(col_step=38, row_step=30)),
            ("near_square_grid", _make_dense_vertical_columns_tight(col_step=42, row_step=36)),
            ("vertical_dominant_with_small_box", _make_manga_vertical_dominant_with_small_horiz_box()),
            ("irregular_horizontal_captions", _make_manga_irregular_horizontal_captions()),
            ("screentone_and_bubbles", _make_screentone_manga()),
        ):
            with self.subTest(case=name):
                choice = choose_document_mode(frame)
                self.assertFalse(choice.document, (name, choice))

    def test_selector_latency_on_1440x1008_frame(self):
        frame = _make_horizontal_document(1440, 1008)
        # Warm up OpenCV buffers before measuring
        choose_document_mode(frame)
        samples = []
        for _ in range(5):
            t0 = time.perf_counter()
            res = choose_document_mode(frame)
            samples.append((time.perf_counter() - t0) * 1000.0)
            self.assertTrue(res.document)
        median_ms = float(np.median(samples))
        print(f"\n[mode_selector] 1440x1008 synthetic doc median={median_ms:.2f}ms (samples={[round(s, 2) for s in samples]})")
        self.assertLess(median_ms, 20.0)

    def test_selector_latency_on_1920x1080_article(self):
        frame = _make_article_with_paragraph_breaks(1080, 1920)
        choose_document_mode(frame)
        samples = []
        for _ in range(5):
            t0 = time.perf_counter()
            res = choose_document_mode(frame)
            samples.append((time.perf_counter() - t0) * 1000.0)
            self.assertTrue(res.document)
        median_ms = float(np.median(samples))
        print(f"\n[mode_selector] 1920x1080 synthetic article median={median_ms:.2f}ms (samples={[round(s, 2) for s in samples]})")
        self.assertLess(median_ms, 20.0)


class AutoModeConfigTests(unittest.TestCase):
    def test_existing_modes_default_and_presets_unchanged(self):
        self.assertEqual(DETECTION_MODES[0], "만화/웹툰 (말풍선·세로쓰기)")
        self.assertEqual(DETECTION_MODES[1], "만화/웹툰 (말풍선·가로쓰기)")
        self.assertEqual(DETECTION_MODES[2], "일반 화면/게임/문서 (범용)")
        self.assertIn(AUTO_DETECTION_MODE, DETECTION_MODES)
        self.assertEqual(AppConfig().detection_mode, DETECTION_MODES[0])
        presets = builtin_presets()
        self.assertEqual(presets["jp_vertical"][1]["detection_mode"], DETECTION_MODES[0])
        self.assertEqual(presets["document"][1]["detection_mode"], DETECTION_MODES[2])

    def test_auto_mode_config_save_and_restore(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            AppConfig(detection_mode=AUTO_DETECTION_MODE).save(path)
            restored = AppConfig.load(path)
            self.assertEqual(restored.detection_mode, AUTO_DETECTION_MODE)

    def test_auto_mode_ui_localization_roundtrip(self):
        en = localize("en", AUTO_DETECTION_MODE)
        zh = localize("zh", AUTO_DETECTION_MODE)
        self.assertNotEqual(en, AUTO_DETECTION_MODE)
        self.assertNotEqual(zh, AUTO_DETECTION_MODE)
        self.assertEqual(retranslate_ui_text(AUTO_DETECTION_MODE, "ko", "en"), en)
        self.assertEqual(retranslate_ui_text(en, "en", "zh"), zh)
        self.assertEqual(retranslate_ui_text(zh, "zh", "ko"), AUTO_DETECTION_MODE)

    def test_switching_to_japanese_source_preserves_auto_detection_mode(self):
        from app.ui.settings import WindowSettingsMixin

        class _FakeCombo:
            def __init__(self, items, index):
                self._items = list(items)
                self.index = index

            def currentData(self):
                return self._items[self.index]

            def setCurrentIndex(self, index):
                self.index = index

        class _FakeWindow(WindowSettingsMixin):
            def __init__(self, initial_index):
                self.combo_detection_mode = _FakeCombo(DETECTION_MODES, initial_index)
                self.live_updates = 0

            def _tr(self, text):
                return text

            def _on_live_setting_changed(self, *_args):
                self.live_updates += 1

        auto_idx = DETECTION_MODES.index(AUTO_DETECTION_MODE)
        win_auto = _FakeWindow(auto_idx)
        win_auto._on_language_or_mode_changed(SOURCE_LANGUAGES[1])
        self.assertEqual(win_auto.combo_detection_mode.currentData(), AUTO_DETECTION_MODE)
        self.assertEqual(win_auto.live_updates, 1)

        win_doc = _FakeWindow(2)
        win_doc._on_language_or_mode_changed(SOURCE_LANGUAGES[1])
        self.assertEqual(win_doc.combo_detection_mode.currentData(), DETECTION_MODES[0])


class AutoModePipelineTests(unittest.TestCase):
    def test_manual_modes_never_call_selector_and_keep_behavior(self):
        doc_frame = _make_horizontal_document(640, 480)
        for mode, expect_comic, expect_vertical in (
            (DETECTION_MODES[0], True, True),
            (DETECTION_MODES[1], True, False),
            (DETECTION_MODES[2], False, False),
        ):
            with self.subTest(mode=mode):
                factory = _RecordingFactory()
                pipeline = TranslationPipeline(
                    AppConfig(
                        embedded_local=False,
                        source_language=SOURCE_LANGUAGES[1],
                        detection_mode=mode,
                        ocr_compute="cpu",
                        fast_text_overlay=True,
                    ),
                    ocr_factory=factory,
                    translation_factory=lambda _: (_FakeTranslator(), None),
                )
                try:
                    with patch("app.pipeline.choose_document_mode", side_effect=AssertionError("must not be called")):
                        result = pipeline.process_frame(doc_frame)
                    self.assertIsNotNone(result)
                    self.assertNotIn("mode_select", result.timings_ms)
                    self.assertNotIn("mode_auto_document", result.timings_ms)
                    self.assertIsNone(result.mode_choice)
                    self.assertEqual(result.selected_mode, mode)
                    self.assertEqual(result.blocks[0].vertical, expect_vertical)
                    if expect_comic:
                        self.assertEqual(factory.calls, ["comic_detect", "comic_ocr"])
                    else:
                        self.assertEqual(factory.calls, ["screen_ocr"])
                finally:
                    pipeline.close()

    def test_auto_mode_switches_per_frame_and_calls_only_one_ocr_path(self):
        comic_frame = _make_comic_speech_bubbles(640, 480)
        doc_frame = _make_horizontal_document(640, 480)
        factory = _RecordingFactory()
        pipeline = TranslationPipeline(
            AppConfig(
                embedded_local=False,
                source_language=SOURCE_LANGUAGES[1],
                detection_mode=AUTO_DETECTION_MODE,
                ocr_compute="cpu",
                fast_text_overlay=True,
            ),
            ocr_factory=factory,
            translation_factory=lambda _: (_FakeTranslator(), None),
        )
        try:
            # Startup ensure_loaded() in auto mode should not eagerly load OCR models
            pipeline.ensure_loaded()
            self.assertEqual(factory.created, [])

            # Frame 1: comic -> comic vertical path only
            res1 = pipeline.process_frame(comic_frame)
            self.assertIsNotNone(res1)
            self.assertEqual(pipeline.config.detection_mode, AUTO_DETECTION_MODE)
            self.assertEqual(res1.selected_mode, DETECTION_MODES[0])
            self.assertFalse(res1.mode_choice.document)
            self.assertIn("mode_select", res1.timings_ms)
            self.assertEqual(res1.timings_ms["mode_auto_document"], 0)
            self.assertEqual(factory.calls, ["comic_detect", "comic_ocr"])
            self.assertTrue(res1.blocks[0].vertical)

            # Frame 2: document -> screen OCR path only
            factory.calls.clear()
            res2 = pipeline.process_frame(doc_frame)
            self.assertIsNotNone(res2)
            self.assertEqual(pipeline.config.detection_mode, AUTO_DETECTION_MODE)
            self.assertEqual(res2.selected_mode, DETECTION_MODES[2])
            self.assertTrue(res2.mode_choice.document)
            self.assertIn("mode_select", res2.timings_ms)
            self.assertEqual(res2.timings_ms["mode_auto_document"], 1)
            self.assertEqual(factory.calls, ["screen_ocr"])
            self.assertFalse(res2.blocks[0].vertical)

            # Frame 3: back to comic -> comic path only, models reused without reload
            factory.calls.clear()
            res3 = pipeline.process_frame(comic_frame)
            self.assertIsNotNone(res3)
            self.assertEqual(res3.selected_mode, DETECTION_MODES[0])
            self.assertFalse(res3.mode_choice.document)
            self.assertEqual(factory.calls, ["comic_detect", "comic_ocr"])
            self.assertEqual(factory.created, ["detector", "japanese_comic_ocr", "screen_ocr"])
        finally:
            pipeline.close()

    def test_auto_mode_propagates_prefer_left_consistently_in_restored_patch(self):
        comic_frame = _make_comic_speech_bubbles(640, 480)
        doc_frame = _make_horizontal_document(640, 480)
        factory = _RecordingFactory()
        pipeline = TranslationPipeline(
            AppConfig(
                embedded_local=False,
                source_language=SOURCE_LANGUAGES[1],
                detection_mode=AUTO_DETECTION_MODE,
                ocr_compute="cpu",
                fast_text_overlay=False,
            ),
            ocr_factory=factory,
            translation_factory=lambda _: (_FakeTranslator(), None),
        )
        seen_prefer_left: list[bool] = []
        from app.pipeline import measure_source_layout as real_measure

        def _spy_measure(*args, **kwargs):
            seen_prefer_left.append(kwargs.get("prefer_left"))
            return real_measure(*args, **kwargs)

        try:
            with patch("app.pipeline.measure_source_layout", side_effect=_spy_measure), \
                 patch("app.pipeline.build_overlay_patch", return_value=object()):
                pipeline.process_frame(comic_frame)
                pipeline.process_frame(doc_frame)
                pipeline.process_frame(comic_frame)
            self.assertEqual(seen_prefer_left, [False, True, False])
        finally:
            pipeline.close()

    def test_auto_mode_multilingual_keeps_comic_and_screen_ocr_keys_separate(self):
        comic_frame = _make_comic_speech_bubbles(640, 480)
        doc_frame = _make_horizontal_document(640, 480)
        factory = _RecordingFactory()
        pipeline = TranslationPipeline(
            AppConfig(
                embedded_local=False,
                source_language=SOURCE_LANGUAGES[0],
                detection_mode=AUTO_DETECTION_MODE,
                ocr_compute="cpu",
                fast_text_overlay=True,
            ),
            ocr_factory=factory,
            translation_factory=lambda _: (_FakeTranslator(), None),
        )
        try:
            res_comic = pipeline.process_frame(comic_frame)
            self.assertEqual(factory.calls, ["comic_detect", "comic_ocr"])
            self.assertEqual(res_comic.blocks[0].source_text, "comic_multi")

            factory.calls.clear()
            res_doc = pipeline.process_frame(doc_frame)
            self.assertEqual(factory.calls, ["screen_ocr"])
            self.assertEqual(res_doc.blocks[0].source_text, "screen_text")

            # Two distinct cached recognizers: comic=True and comic=False
            self.assertEqual(len(pipeline.rapid_ocrs), 2)
            self.assertEqual(factory.created, ["detector", "comic_multi_ocr", "screen_ocr"])
        finally:
            pipeline.close()


if __name__ == "__main__":
    unittest.main()
