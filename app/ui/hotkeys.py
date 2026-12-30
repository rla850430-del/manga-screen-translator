"""Windows native hotkey identifiers and registration."""
from __future__ import annotations

from ctypes import wintypes
import ctypes

from PySide6.QtGui import QKeySequence, QShortcut


WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000
HOTKEY_TOGGLE_OVERLAY = 1
HOTKEY_TOGGLE_MONITORING = 2
HOTKEY_FORCE_REFRESH = 3
HOTKEY_SELECT_REGION = 4
HOTKEY_CLEAR_REGION = 5
HOTKEY_COPY_TRANSLATION = 6
HOTKEY_COPY_TRANSLATED_IMAGE = 7
HOTKEY_COPY_SOURCE = 8
HOTKEY_COPY_TRANSLATION_NUMPAD = 9
HOTKEY_COPY_SOURCE_NUMPAD = 10
HOTKEY_COPY_TRANSLATED_IMAGE_NUMPAD = 11
HOTKEY_TOGGLE_EXPANSION = 12
HOTKEY_TOGGLE_EXPANSION_NUMPAD = 13
VK_ADD = 0x6B
VK_SUBTRACT = 0x6D


class WindowHotkeyMixin:
    """Register and unregister shortcuts for the active window."""

    def _register_hotkeys(self) -> None:
        user32 = ctypes.windll.user32
        hwnd = wintypes.HWND(int(self.winId()))
        overlay_key = "F8"
        if user32.RegisterHotKey(hwnd, HOTKEY_TOGGLE_OVERLAY, MOD_NOREPEAT, 0x77):
            self._registered_hotkeys.add(HOTKEY_TOGGLE_OVERLAY)
        elif user32.RegisterHotKey(hwnd, HOTKEY_TOGGLE_OVERLAY, MOD_CONTROL | MOD_NOREPEAT, 0x77):
            self._registered_hotkeys.add(HOTKEY_TOGGLE_OVERLAY)
            overlay_key = "Ctrl+F8"
        else:
            self._overlay_shortcut = QShortcut(QKeySequence("F8"), self)
            self._overlay_shortcut.setAutoRepeat(False)
            self._overlay_shortcut.activated.connect(self._toggle_overlay_hotkey)
            overlay_key = self._tr("F8 (앱 창 활성화 시)")
        self.chk_show_overlay.setText(self._tr("번역 오버레이 표시 (끄면 기본적으로 일시정지)") + " · " + overlay_key)
        shortcuts = [overlay_key + self._tr("(오버레이 토글)")]
        for hk, vk, label in (
            (HOTKEY_TOGGLE_MONITORING, 0x78, self._tr("F9(감시 시작/중지)")),
            (HOTKEY_FORCE_REFRESH, 0x79, self._tr("F10(즉시 번역)")),
        ):
            if user32.RegisterHotKey(hwnd, hk, MOD_NOREPEAT, vk):
                self._registered_hotkeys.add(hk)
                shortcuts.append(label)
        unavailable = []
        for hk, vk, shortcut, label in (
            (HOTKEY_COPY_TRANSLATION, 0x31, "Alt+1", "Alt+1(번역문 복사)"),
            (HOTKEY_COPY_SOURCE, 0x32, "Alt+2", "Alt+2(OCR 원문 복사)"),
            (HOTKEY_COPY_TRANSLATION_NUMPAD, 0x61, "Alt+Num1", "Alt+Num1(번역문 복사)"),
            (HOTKEY_COPY_SOURCE_NUMPAD, 0x62, "Alt+Num2", "Alt+Num2(OCR 원문 복사)"),
            (HOTKEY_COPY_TRANSLATED_IMAGE, 0x33, "Alt+3", "Alt+3(번역 화면 복사)"),
            (HOTKEY_COPY_TRANSLATED_IMAGE_NUMPAD, 0x63, "Alt+Num3", "Alt+Num3(번역 화면 복사)"),
            (HOTKEY_TOGGLE_EXPANSION, 0x34, "Alt+4", "Alt+4(잘린 번역 읽기·다음 쪽·다음 칸·닫기)"),
            (HOTKEY_TOGGLE_EXPANSION_NUMPAD, 0x64, "Alt+Num4", "Alt+Num4(잘린 번역 읽기·다음 쪽·다음 칸·닫기)"),
        ):
            if user32.RegisterHotKey(hwnd, hk, MOD_ALT | MOD_NOREPEAT, vk):
                self._registered_hotkeys.add(hk)
                shortcuts.append(self._tr(label))
            else:
                unavailable.append(self._tr("단축키 {shortcut}을 등록할 수 없습니다.").format(shortcut=shortcut))
        for button, label, keys in (
            (self.btn_copy_translation, "번역문 복사", ((HOTKEY_COPY_TRANSLATION, "Alt+1"), (HOTKEY_COPY_TRANSLATION_NUMPAD, "Alt+Num1"))),
            (self.btn_copy_source, "OCR 원문 복사", ((HOTKEY_COPY_SOURCE, "Alt+2"), (HOTKEY_COPY_SOURCE_NUMPAD, "Alt+Num2"))),
        ):
            registered = [key for identifier, key in keys if identifier in self._registered_hotkeys]
            button.setText(self._tr(label) + (f" ({registered[0]})" if registered else ""))
            button.setToolTip(" / ".join(registered) if registered else self._tr("단축키를 등록할 수 없어 버튼으로 복사하세요."))
        self.lbl_status.setToolTip("\n".join(unavailable))
        self.lbl_status.setText(self._tr("대기 중 · 단축키 ") + " / ".join(shortcuts))

    def _sync_region_hotkeys(self) -> None:
        user32 = ctypes.windll.user32
        hwnd = wintypes.HWND(int(self.winId()))
        for hotkey, vk, button, label, shortcut in (
            (HOTKEY_SELECT_REGION, VK_ADD, self.btn_select_region, "영역 드래그 선택", "Alt+Num+"),
            (HOTKEY_CLEAR_REGION, VK_SUBTRACT, self.btn_clear_region, "영역 해제", "Alt+Num−"),
        ):
            enabled = self.chk_watch_region.isChecked()
            if enabled and hotkey not in self._registered_hotkeys:
                if user32.RegisterHotKey(hwnd, hotkey, MOD_ALT | MOD_NOREPEAT, vk):
                    self._registered_hotkeys.add(hotkey)
            elif not enabled and hotkey in self._registered_hotkeys:
                user32.UnregisterHotKey(hwnd, hotkey)
                self._registered_hotkeys.discard(hotkey)
            registered = hotkey in self._registered_hotkeys
            button.setText(self._tr(label) + (f" ({shortcut})" if registered else ""))
            button.setToolTip(
                self._tr("단축키 {shortcut}을 등록할 수 없습니다.").format(shortcut=shortcut)
                if enabled and not registered else ""
            )

    def _unregister_hotkeys(self) -> None:
        hwnd = wintypes.HWND(int(self.winId()))
        for hk in self._registered_hotkeys:
            ctypes.windll.user32.UnregisterHotKey(hwnd, hk)
        self._registered_hotkeys.clear()

    def _dispatch_native_hotkey(self, eventType, message) -> bool:
        if eventType in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY:
                if msg.wParam == HOTKEY_TOGGLE_OVERLAY:
                    self._toggle_overlay_hotkey()
                elif msg.wParam == HOTKEY_TOGGLE_MONITORING:
                    self._toggle_monitoring()
                elif msg.wParam == HOTKEY_FORCE_REFRESH:
                    self._force_refresh()
                elif msg.wParam == HOTKEY_SELECT_REGION:
                    if self.chk_watch_region.isChecked() and HOTKEY_SELECT_REGION in self._registered_hotkeys:
                        self._open_region_selector()
                elif msg.wParam == HOTKEY_CLEAR_REGION:
                    if self.chk_watch_region.isChecked() and HOTKEY_CLEAR_REGION in self._registered_hotkeys:
                        self._clear_region()
                elif msg.wParam in (HOTKEY_COPY_TRANSLATION, HOTKEY_COPY_TRANSLATION_NUMPAD):
                    if msg.wParam in self._registered_hotkeys:
                        self._copy_latest_translation()
                elif msg.wParam in (HOTKEY_COPY_SOURCE, HOTKEY_COPY_SOURCE_NUMPAD):
                    if msg.wParam in self._registered_hotkeys:
                        self._copy_latest_source()
                elif msg.wParam in (HOTKEY_COPY_TRANSLATED_IMAGE, HOTKEY_COPY_TRANSLATED_IMAGE_NUMPAD):
                    if msg.wParam in self._registered_hotkeys:
                        self._copy_translated_image()
                elif msg.wParam in (HOTKEY_TOGGLE_EXPANSION, HOTKEY_TOGGLE_EXPANSION_NUMPAD):
                    if msg.wParam in self._registered_hotkeys:
                        self._toggle_translation_expansion()
                else:
                    return False
                return True
        return False
