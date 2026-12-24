import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QObject, QRect, Qt, Signal
from PySide6.QtWidgets import QApplication

from app import overlay as o
from app.capture import Rect
from app.ui.monitoring import WindowMonitoringMixin


class Screen(QObject):
    geometryChanged = Signal(QRect)
    logicalDotsPerInchChanged = Signal(float)
    physicalDotsPerInchChanged = Signal(float)

    def __init__(self, handle, geo, scale=1):
        super().__init__()
        self.handle = handle
        self.geo = geo
        self.scale = scale

    def nativeInterface(self):
        if self.handle is None:
            raise AttributeError
        return Mock(handle=lambda: self.handle)

    def name(self):
        return "HDMI"

    def geometry(self):
        return self.geo

    def devicePixelRatio(self):
        return self.scale


class Displays(QObject):
    screenAdded = Signal(object)
    screenRemoved = Signal(object)


class MultiMonitorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.a = Screen(1, QRect(0, 0, 2560, 1440))
        self.b = Screen(2, QRect(2560, 0, 720, 1280), 1.5)
        self.bounds = (2560, 0, 3640, 1920)

    def test_handle_beats_geometry_and_duplicate_names(self):
        self.a.geo = self.b.geo
        self.a.scale = 1.5
        with patch.object(o.win32api, "MonitorFromPoint", return_value=2), \
                patch.object(o.win32api, "GetMonitorInfo", return_value={"Monitor": self.bounds}), \
                patch.object(o.QGuiApplication, "screens", return_value=[self.a, self.b]):
            self.assertEqual(o._screen_for_physical_point(2560, 0), (self.b, (2560, 0)))
        self.assertIsNone(o._match_screen(3, self.bounds, [self.a, self.b]))

    def test_missing_handle_tolerance_and_single_screen(self):
        self.b.handle = None
        for delta in (0, 2, 3):
            bounds = (2560, 0, 3640 + delta, 1920 - delta)
            self.assertIs(o._match_screen(2, bounds, [self.a, self.b]), self.b if delta <= 2 else None)
        self.assertIs(o._match_screen(2, self.bounds, [self.a]), self.a)

    def test_negative_portrait_scales(self):
        for scale in (1, 1.25, 1.5, 2):
            screen = Screen(None, QRect(-1200, -300, int(1200 / scale), int(2100 / scale)), scale)
            bounds = (-1200, -300, 0, 1800)
            self.assertIs(o._match_screen(9, bounds, [screen, self.a]), screen)
            geo, dpr = o._logical_rect_for_physical(Rect(-1050, -150, 600, 1800), screen, bounds[:2])
            self.assertEqual(dpr, scale)
            self.assertEqual(geo, QRect(-1200 + int(150 / scale), -300 + int(150 / scale),
                                         int(600 / scale), int(1800 / scale)))

    def test_hide_and_retry_without_layout_change(self):
        for cls in (o.TranslationOverlayWindow, o.RegionOutlineWindow):
            win = cls()
            rect = Rect(10, 20, 100, 100)
            with patch.object(o, "_screen_for_physical_point", side_effect=[
                    (self.a, (0, 0)), (None, (0, 0)), (None, (0, 0)), (self.a, (0, 0))]), \
                    patch.object(o, "exclude_window_from_capture", return_value=True):
                win.update_geometry_physical(rect)
                win.show()
                self.assertTrue(win.isVisible())
                self.assertFalse(win.update_geometry_physical(rect))
                win.show()
                self.assertFalse(win.isVisible())
                self.assertFalse(win.update_geometry_physical(rect))
                win.show()
                self.assertTrue(win.isVisible())
                win.close()

    def selector(self, monitors=None):
        self.displays = Displays()
        controller = o.RegionSelectorOverlay()
        results = []
        controller.region_selected.connect(results.append)
        with patch.object(o, "QGuiApplication") as gui, \
                patch.object(o.win32api, "EnumDisplayMonitors", return_value=monitors if monitors is not None else [
                    (1, None, (0, 0, 2560, 1440)), (2, None, self.bounds)]), \
                patch.object(o, "physical_cursor_position", return_value=(2559, 100)):
            gui.instance.return_value = self.displays
            self.displays.screens = lambda: [self.a, self.b]
            controller.show()
        self.addCleanup(controller.close)
        return controller, results, *controller._windows

    def test_drag_directions_and_physical_minimum(self):
        for dx, dy in ((100, 1800), (-100, 1800), (100, -1800), (-100, -1800),
                       (39, 40), (40, 39), (40, 40)):
            c, results, a, b = self.selector()
            start = (2510 if dx > 0 else 2609, 0 if dy > 0 else 1799)
            end = (start[0] + dx - (1 if dx > 0 else -1), 0 if dy < 0 else dy - 1)
            event = Mock(button=lambda: Qt.MouseButton.LeftButton)
            with patch.object(o, "physical_cursor_position", side_effect=[start, (2560, 100), end]):
                self.assertTrue(a.has_cursor())
                self.assertFalse(b.has_cursor())
                a.mousePressEvent(event)
                a.mouseMoveEvent(event)
                self.assertFalse(a.has_cursor())
                self.assertTrue(b.has_cursor())
                a.mouseReleaseEvent(event)
            c.close()
            expected = Rect(2510, 0, abs(dx), abs(dy)) if min(abs(dx), abs(dy)) >= 40 else None
            self.assertEqual(results, [expected])

    def test_no_border_at_seam(self):
        c, _, a, b = self.selector()
        c._start, c._cursor = (2500, 100), (2700, 400)
        for window, x in ((a, a.width() - 1), (b, 0)):
            image = window.grab().toImage()
            self.assertEqual(image.pixelColor(x, 150).alpha(), 0)
            self.assertGreater(image.pixelColor(x, 10).alpha(), 0)

    def test_cancel_once(self):
        for action in ("escape", "right", "external", "close", "error", "add", "remove", "geometry",
                       "logical", "physical"):
            with self.subTest(action=action):
                c, results, a, b = self.selector()
                with patch.object(o, "physical_cursor_position", side_effect=OSError):
                    {
                        "escape": lambda: b.keyPressEvent(Mock(key=lambda: Qt.Key.Key_Escape)),
                        "right": lambda: a.mousePressEvent(Mock(button=lambda: Qt.MouseButton.RightButton)),
                        "external": b.close,
                        "close": c.close,
                        "error": c._track,
                        "add": lambda: self.displays.screenAdded.emit(self.a),
                        "remove": lambda: self.displays.screenRemoved.emit(self.b),
                        "geometry": lambda: self.a.geometryChanged.emit(QRect()),
                        "logical": lambda: self.b.logicalDotsPerInchChanged.emit(120),
                        "physical": lambda: self.b.physicalDotsPerInchChanged.emit(144),
                    }[action]()
                self.assertFalse(a.isVisible() or b.isVisible())
                c._finish()
                self.assertEqual(results, [] if action == "close" else [None])

    def test_outline_resynced_on_region_tick(self):
        ui = Mock()
        rect = Rect(0, 0, 40, 40)
        ui._selected_region = rect
        WindowMonitoringMixin._on_rect_updated(ui, rect)
        ui._sync_region_outline.assert_called_once_with()

    def test_extra_monitor_and_clones(self):
        first = (1, None, (0, 0, 2560, 1440))
        self.b.handle = None
        monitors = [first, (2, None, self.bounds), (3, None, (-100, 0, 0, 100))]
        self.assertEqual(len(self.selector(monitors)[2:]), 2)
        self.b.geo, self.b.scale = self.a.geo, 1
        self.assertEqual(len(self.selector([first, (2, None, first[2])])[2:]), 1)

    def test_open_failure_status_only(self):
        c, results = self.selector([(1, None, (0, 0, 2560, 1440))])
        self.assertEqual(results, [None])
        ui = Mock(_selector=c, _tr=lambda text: text)
        WindowMonitoringMixin._on_region_selected(ui, None)
        ui.lbl_status.setText.assert_called_once_with("화면 정보를 읽지 못해 영역 선택을 열지 못했습니다. 다시 시도하세요.")
        ui._selector, _, a, _ = self.selector()
        a.keyPressEvent(Mock(key=lambda: Qt.Key.Key_Escape))
        WindowMonitoringMixin._on_region_selected(ui, None)
        ui.lbl_status.setText.assert_called_once()

    def test_point_failure_and_removed_screen(self):
        with patch.object(o.win32api, "MonitorFromPoint", side_effect=o.pywintypes.error):
            self.assertEqual(o._screen_for_physical_point(1, 1), (None, (0, 0)))
        with patch.object(o.win32api, "MonitorFromPoint", return_value=3), \
                patch.object(o.win32api, "GetMonitorInfo", return_value={"Monitor": (-200, 0, 0, 100)}), \
                patch.object(o.QGuiApplication, "screens", return_value=[self.a, self.b]):
            self.assertEqual(o._screen_for_physical_point(-1, 1), (None, (-200, 0)))
        self.a.geometry = Mock(side_effect=RuntimeError)
        self.assertIs(o._match_screen(3, self.bounds, [self.a, self.b]), self.b)

    def test_toggle_retry_and_target_reset(self):
        win = o.TranslationOverlayWindow()
        self.addCleanup(win.close)
        ui = Mock(overlay=win, _worker=None)
        ui.config.background_translation = False
        rect = Rect(10, 20, 100, 100)
        with patch.object(o, "_screen_for_physical_point", side_effect=[
                (None, (0, 0)), (self.a, (0, 0)), (None, (0, 0))]), \
                patch.object(o, "exclude_window_from_capture", return_value=True):
            win.update_geometry_physical(rect)
            WindowMonitoringMixin._on_toggle_overlay(ui, False)
            WindowMonitoringMixin._on_toggle_overlay(ui, True)
            self.assertTrue(win.isVisible())
            win.update_geometry_physical(rect)
            WindowMonitoringMixin._on_rect_updated(ui, None)
            win.show()
            self.assertFalse(win.isVisible())

    def test_activation_and_hover(self):
        c, _, a, b = self.selector()
        a.update, b.update, a.activateWindow = Mock(), Mock(), Mock()
        with patch.object(o, "physical_cursor_position", side_effect=[(5, 1), (2600, 1)]):
            c._track()
            a.update.assert_not_called()
            b.update.assert_not_called()
            c._track()
            a.update.assert_called_once_with()
            b.update.assert_called_once_with()
        c._cursor = (-1, -1)
        c.activateWindow()
        a.activateWindow.assert_called_once_with()
