from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass

import cv2
import mss
import numpy as np
import pywintypes
from mss.exception import ScreenShotError
import win32api
import win32con
import win32ui
import win32gui

DWMWA_EXTENDED_FRAME_BOUNDS = 9
DWMWA_CLOAKED = 14
WDA_EXCLUDEFROMCAPTURE = 0x00000011
PW_RENDERFULLCONTENT = 0x00000002


@dataclass(frozen=True)
class Rect:
    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def is_valid(self) -> bool:
        return self.width >= 32 and self.height >= 32


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    rect: Rect


def enable_dpi_awareness() -> None:
    """Ensure coordinates match physical screen pixels across DPI-scaled monitors."""
    try:
        setter = ctypes.windll.user32.SetProcessDpiAwarenessContext
        setter.argtypes = [ctypes.c_void_p]
        setter.restype = wintypes.BOOL
        if setter(ctypes.c_void_p(-4)):  # PER_MONITOR_AWARE_V2
            return
    except (AttributeError, OSError):
        pass
    try:
        if ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0:
            return
    except (AttributeError, OSError):
        pass
    ctypes.windll.user32.SetProcessDPIAware()


def physical_cursor_position() -> tuple[int, int]:
    point = wintypes.POINT()
    if not ctypes.windll.user32.GetPhysicalCursorPos(ctypes.byref(point)):
        raise OSError("Unable to read the physical cursor position.")
    return point.x, point.y


def monitor_scale_for_rect(rect: Rect) -> float:
    """Return the display DPI scale factor (e.g. 1.0, 1.5, 2.0) for a physical rect."""
    try:
        cx = rect.left + rect.width // 2
        cy = rect.top + rect.height // 2
        monitor = win32api.MonitorFromPoint((cx, cy), win32con.MONITOR_DEFAULTTONEAREST)
        dpi_x = wintypes.UINT()
        dpi_y = wintypes.UINT()
        hr = ctypes.windll.shcore.GetDpiForMonitor(
            wintypes.HMONITOR(int(monitor)),
            0,  # MDT_EFFECTIVE_DPI
            ctypes.byref(dpi_x),
            ctypes.byref(dpi_y),
        )
        if hr == 0 and dpi_x.value > 0:
            return dpi_x.value / 96.0
    except Exception:
        pass
    return 1.0


def exclude_window_from_capture(hwnd: int) -> bool:
    """Hide a window from screen capture APIs (mss/BitBlt/OBS) on Windows 10 2004+."""
    try:
        user32 = ctypes.windll.user32
        fn = user32.SetWindowDisplayAffinity
        fn.argtypes = [wintypes.HWND, wintypes.DWORD]
        fn.restype = wintypes.BOOL
        return bool(fn(wintypes.HWND(hwnd), wintypes.DWORD(WDA_EXCLUDEFROMCAPTURE)))
    except Exception:
        return False


def get_window_rect(hwnd: int) -> Rect | None:
    if not hwnd or not win32gui.IsWindow(hwnd):
        return None
    if win32gui.IsIconic(hwnd) or not win32gui.IsWindowVisible(hwnd):
        return None

    rect_struct = wintypes.RECT()
    try:
        dwmapi = ctypes.windll.dwmapi
        hr = dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd),
            wintypes.DWORD(DWMWA_EXTENDED_FRAME_BOUNDS),
            ctypes.byref(rect_struct),
            ctypes.sizeof(rect_struct),
        )
        if hr == 0:
            w = rect_struct.right - rect_struct.left
            h = rect_struct.bottom - rect_struct.top
            r = Rect(rect_struct.left, rect_struct.top, w, h)
            if r.is_valid():
                return r
    except Exception:
        pass

    try:
        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
        r = Rect(left, top, right - left, bottom - top)
        return r if r.is_valid() else None
    except Exception:
        return None


def is_foreground_window(hwnd: int) -> bool:
    return win32gui.GetForegroundWindow() == hwnd and not win32gui.IsIconic(hwnd)


class WindowCaptureBlockedError(RuntimeError):
    def __init__(self, message: str = "The selected window blocks screen capture.") -> None:
        super().__init__(message)


def _get_window_display_affinity(hwnd: int) -> int | None:
    try:
        getter = ctypes.windll.user32.GetWindowDisplayAffinity
        getter.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        getter.restype = wintypes.BOOL
        affinity = wintypes.DWORD()
        if getter(hwnd, ctypes.byref(affinity)):
            return affinity.value
    except (AttributeError, OSError):
        pass
    return None


def _can_capture_visible_window(hwnd: int, rect: Rect) -> bool:
    """Check that the rectangle is still occupied by the selected foreground window."""
    if not is_foreground_window(hwnd) or get_window_rect(hwnd) != rect:
        return False

    seen = {hwnd}
    try:
        above = win32gui.GetWindow(hwnd, win32con.GW_HWNDPREV)
        while above:
            if above in seen:
                return False
            seen.add(above)
            if win32gui.IsWindowVisible(above) and not win32gui.IsIconic(above):
                left, top, right, bottom = win32gui.GetWindowRect(above)
                if left < rect.right and right > rect.left and top < rect.bottom and bottom > rect.top:
                    cloaked = wintypes.DWORD()
                    ctypes.windll.dwmapi.DwmGetWindowAttribute(
                        wintypes.HWND(above), wintypes.DWORD(DWMWA_CLOAKED),
                        ctypes.byref(cloaked), ctypes.sizeof(cloaked),
                    )
                    affinity = _get_window_display_affinity(above)
                    if not cloaked.value and affinity != WDA_EXCLUDEFROMCAPTURE:
                        return False
            above = win32gui.GetWindow(above, win32con.GW_HWNDPREV)
    except pywintypes.error:
        return False
    return True


def _grab_window(hwnd: int, rect: Rect) -> np.ndarray:
    """Render the selected window itself, then crop its invisible borders."""
    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
    width, height = right - left, bottom - top
    x, y = rect.left - left, rect.top - top
    if x < 0 or y < 0 or x + rect.width > width or y + rect.height > height:
        raise RuntimeError("선택한 창의 크기가 변경되었습니다.")

    window_dc = win32gui.GetWindowDC(hwnd)
    if not window_dc:
        raise RuntimeError("선택한 창을 캡처할 수 없습니다.")
    memory_dc = None
    bitmap = None
    try:
        source_dc = win32ui.CreateDCFromHandle(window_dc)
        memory_dc = source_dc.CreateCompatibleDC()
        bitmap = win32ui.CreateBitmap()
        bitmap.CreateCompatibleBitmap(source_dc, width, height)
        memory_dc.SelectObject(bitmap)
        memory_dc.PatBlt((0, 0), (width, height), win32con.BLACKNESS)

        render = ctypes.windll.user32.PrintWindow
        handle = wintypes.HWND(hwnd)
        dc_handle = wintypes.HDC(memory_dc.GetSafeHdc())
        rendered = render(handle, dc_handle, PW_RENDERFULLCONTENT)
        pixels = bitmap.GetBitmapBits(True) if rendered else b""
        if not pixels or not np.frombuffer(pixels, dtype=np.uint8).any():
            if not render(handle, dc_handle, 0):
                raise RuntimeError("선택한 창이 직접 캡처를 지원하지 않습니다.")
            pixels = bitmap.GetBitmapBits(True)

        info = bitmap.GetInfo()
        channels = info["bmBitsPixel"] // 8
        if channels not in (3, 4):
            raise RuntimeError("선택한 창의 캡처 색상 형식을 지원하지 않습니다.")
        pixels = np.frombuffer(pixels, dtype=np.uint8)
        rows = pixels.reshape(height, info["bmWidthBytes"])
        frame = rows[:, :width * channels].reshape(height, width, channels)
        return np.ascontiguousarray(frame[y:y + rect.height, x:x + rect.width, :3])
    finally:
        if memory_dc is not None:
            memory_dc.DeleteDC()
        if bitmap is not None and bitmap.GetHandle():
            win32gui.DeleteObject(bitmap.GetHandle())
        win32gui.ReleaseDC(hwnd, window_dc)


def list_capturable_windows(exclude_pids: set[int] | None = None) -> list[WindowInfo]:
    """Return visible top-level windows with non-empty titles."""
    windows: list[WindowInfo] = []
    exclude_pids = exclude_pids or set()
    user32 = ctypes.windll.user32
    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        try:
            if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
                return True
            title = win32gui.GetWindowText(hwnd).strip()
            if not title:
                return True
            ex_style = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
            if ex_style & win32con.WS_EX_TOOLWINDOW:
                return True
            if exclude_pids:
                pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
                if pid.value in exclude_pids:
                    return True
            rect = get_window_rect(hwnd)
            if rect and rect.width >= 150 and rect.height >= 150:
                windows.append(WindowInfo(hwnd=hwnd, title=title, rect=rect))
        except Exception:
            pass
        return True

    user32.EnumWindows(enum_proc_type(_callback), 0)
    return windows


class ScreenCapturer:
    """Thread-local capturer for desktop regions and selected windows."""

    def __init__(self) -> None:
        self._sct: mss.mss | None = None

    def grab(self, rect: Rect) -> np.ndarray:
        """Capture the desktop region without layered windows such as the overlay."""
        screen_dc = win32gui.GetDC(0)
        if not screen_dc:
            raise RuntimeError("화면 영역을 캡처할 수 없습니다.")
        memory_dc = None
        bitmap = None
        try:
            source_dc = win32ui.CreateDCFromHandle(screen_dc)
            memory_dc = source_dc.CreateCompatibleDC()
            bitmap = win32ui.CreateBitmap()
            bitmap.CreateCompatibleBitmap(source_dc, rect.width, rect.height)
            memory_dc.SelectObject(bitmap)
            memory_dc.BitBlt(
                (0, 0), (rect.width, rect.height), source_dc, (rect.left, rect.top), win32con.SRCCOPY,
            )
            info = bitmap.GetInfo()
            channels = info["bmBitsPixel"] // 8
            if channels not in (3, 4):
                raise RuntimeError("화면 영역의 캡처 색상 형식을 지원하지 않습니다.")
            rows = np.frombuffer(bitmap.GetBitmapBits(True), dtype=np.uint8).reshape(
                rect.height, info["bmWidthBytes"],
            )
            frame = rows[:, :rect.width * channels].reshape(rect.height, rect.width, channels)
            return np.ascontiguousarray(frame[:, :, :3])
        finally:
            if memory_dc is not None:
                memory_dc.DeleteDC()
            if bitmap is not None and bitmap.GetHandle():
                win32gui.DeleteObject(bitmap.GetHandle())
            win32gui.ReleaseDC(0, screen_dc)

    def _grab_desktop_with_layers(self, rect: Rect) -> np.ndarray:
        if self._sct is None:
            self._sct = mss.mss()
        monitor = {
            "left": int(rect.left),
            "top": int(rect.top),
            "width": int(rect.width),
            "height": int(rect.height),
        }
        shot = self._sct.grab(monitor)
        bgra = np.asarray(shot, dtype=np.uint8)
        return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)

    def grab_selected_window(self, hwnd: int, rect: Rect) -> np.ndarray:
        if _get_window_display_affinity(hwnd):
            raise WindowCaptureBlockedError

        # Desktop capture can read hardware-accelerated windows that render blank to PrintWindow.
        if _can_capture_visible_window(hwnd, rect):
            try:
                frame = self._grab_desktop_with_layers(rect)
            except ScreenShotError:
                pass
            else:
                if _can_capture_visible_window(hwnd, rect):
                    return frame
        return _grab_window(hwnd, rect)

    def close(self) -> None:
        if self._sct is not None:
            self._sct.close()
            self._sct = None


DIFF_THUMBNAIL_SIZE = (256, 256)
MAX_FRAME_DIFF = 255.0


@dataclass(frozen=True, eq=False)
class FrameSignature:
    """Downscaled grayscale thumbnail used to compare frames cheaply.

    The monitor compares each capture with several earlier frames. Computing
    the thumbnail once per capture avoids resizing the same frame repeatedly.
    """

    shape: tuple[int, ...]
    thumbnail: np.ndarray


def frame_signature(frame: np.ndarray | None) -> FrameSignature | None:
    if frame is None:
        return None
    small = cv2.resize(frame, DIFF_THUMBNAIL_SIZE, interpolation=cv2.INTER_AREA)
    return FrameSignature(frame.shape, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))


def signature_diff(a: FrameSignature | None, b: FrameSignature | None) -> float:
    """Mean absolute difference (0..255); different sizes count as a full change."""
    if a is None or b is None or a.shape != b.shape:
        return MAX_FRAME_DIFF
    return float(np.mean(cv2.absdiff(a.thumbnail, b.thumbnail)))


def compute_frame_diff(frame_a: np.ndarray | None, frame_b: np.ndarray | None) -> float:
    """Compute mean absolute difference (0..255) on downscaled grayscale thumbnails."""
    if frame_a is None or frame_b is None or frame_a.shape != frame_b.shape:
        return MAX_FRAME_DIFF
    return signature_diff(frame_signature(frame_a), frame_signature(frame_b))
