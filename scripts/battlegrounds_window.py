"""Capture and operate a foreground Windows client using ordinary desktop input."""

import ctypes as ct
from ctypes import wintypes as wt
from pathlib import Path
from threading import Event, Thread
from time import sleep


class MouseInput(ct.Structure):
    _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("data", wt.DWORD),
                ("flags", wt.DWORD), ("time", wt.DWORD), ("extra", ct.c_size_t)]


class KeyboardInput(ct.Structure):
    _fields_ = [("key", wt.WORD), ("scan", wt.WORD), ("flags", wt.DWORD),
                ("time", wt.DWORD), ("extra", ct.c_size_t)]


class InputData(ct.Union):
    _fields_ = [("mouse", MouseInput), ("keyboard", KeyboardInput)]


class Input(ct.Structure):
    _fields_ = [("kind", wt.DWORD), ("data", InputData)]


class BitmapHeader(ct.Structure):
    _fields_ = [("size", wt.DWORD), ("width", wt.LONG), ("height", wt.LONG),
                ("planes", wt.WORD), ("bits", wt.WORD), ("compression", wt.DWORD),
                ("image_size", wt.DWORD), ("x_density", wt.LONG), ("y_density", wt.LONG),
                ("colors", wt.DWORD), ("important_colors", wt.DWORD)]


def bind(library, name, restype, *argtypes):
    function = getattr(library, name)
    function.restype, function.argtypes = restype, argtypes
    return function


class DesktopCapture:
    """Reuse a top-down bitmap sized to the visible client rectangle."""

    def __init__(self, user, size):
        from PIL import Image

        self.image = Image
        self.size = size
        self.user = user
        gdi = self.gdi = ct.WinDLL("gdi32", use_last_error=True)
        bind(user, "GetDC", wt.HDC, wt.HWND)
        bind(user, "ReleaseDC", ct.c_int, wt.HWND, wt.HDC)
        bind(gdi, "CreateCompatibleDC", wt.HDC, wt.HDC)
        bind(gdi, "CreateDIBSection", wt.HBITMAP, wt.HDC, ct.POINTER(BitmapHeader), wt.UINT,
             ct.POINTER(ct.c_void_p), wt.HANDLE, wt.DWORD)
        bind(gdi, "SelectObject", wt.HANDLE, wt.HDC, wt.HANDLE)
        bind(gdi, "BitBlt", wt.BOOL, wt.HDC, ct.c_int, ct.c_int, ct.c_int, ct.c_int,
             wt.HDC, ct.c_int, ct.c_int, wt.DWORD)
        bind(gdi, "GdiFlush", wt.BOOL)
        bind(gdi, "DeleteObject", wt.BOOL, wt.HANDLE)
        bind(gdi, "DeleteDC", wt.BOOL, wt.HDC)

        self.screen = user.GetDC(None)
        self.memory = self.bitmap = self.original = None
        self.bits = ct.c_void_p()
        try:
            if not self.screen:
                raise ct.WinError(ct.get_last_error())
            self.memory = gdi.CreateCompatibleDC(self.screen)
            if not self.memory:
                raise ct.WinError(ct.get_last_error())
            header = BitmapHeader(size=ct.sizeof(BitmapHeader), width=size[0], height=-size[1],
                                  planes=1, bits=32)
            self.bitmap = gdi.CreateDIBSection(self.screen, ct.byref(header), 0,
                                               ct.byref(self.bits), None, 0)
            if not self.bitmap or not self.bits:
                raise ct.WinError(ct.get_last_error())
            original = gdi.SelectObject(self.memory, self.bitmap)
            if not original or original == ct.c_void_p(-1).value:
                raise ct.WinError(ct.get_last_error())
            self.original = original
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.original:
            self.gdi.SelectObject(self.memory, self.original)
        if self.bitmap:
            self.gdi.DeleteObject(self.bitmap)
        if self.memory:
            self.gdi.DeleteDC(self.memory)
        if self.screen:
            self.user.ReleaseDC(None, self.screen)

    def read(self, left, top):
        width, height = self.size
        if not self.gdi.BitBlt(self.memory, 0, 0, width, height,
                               self.screen, left, top, 0x00CC0020) or not self.gdi.GdiFlush():
            raise ct.WinError(ct.get_last_error())
        pixels = ct.string_at(self.bits, width * height * 4)
        return self.image.frombytes("RGB", self.size, pixels, "raw", "BGRX")


MOUSE_DOWN, MOUSE_UP = 0x0002, 0x0004
KEY_UP, VK_F12 = 0x0002, 0x7B


def key_code(name):
    name = name.upper()
    if len(name) == 1 and name in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
        return ord(name)
    function_keys = {f"F{i}": 0x6F + i for i in range(1, 12)}
    if name in function_keys:
        return function_keys[name]
    raise ValueError("Box shortcuts must be a single A–Z, 0–9, or F1–F11 key")


class ClientWindow:
    def __init__(self, allowed_executable="Hearthstone.exe"):
        self.user = ct.WinDLL("user32", use_last_error=True)
        self.kernel = ct.WinDLL("kernel32", use_last_error=True)
        self._bind(self.user, "SetProcessDpiAwarenessContext", wt.BOOL, wt.HANDLE)(-4)
        self._bind(self.user, "GetForegroundWindow", wt.HWND)
        self._bind(self.user, "GetWindowThreadProcessId", wt.DWORD, wt.HWND, ct.POINTER(wt.DWORD))
        self._bind(self.user, "GetClientRect", wt.BOOL, wt.HWND, ct.POINTER(wt.RECT))
        self._bind(self.user, "ClientToScreen", wt.BOOL, wt.HWND, ct.POINTER(wt.POINT))
        self._bind(self.user, "WindowFromPoint", wt.HWND, wt.POINT)
        self._bind(self.user, "GetAncestor", wt.HWND, wt.HWND, wt.UINT)
        self._bind(self.user, "GetAsyncKeyState", wt.SHORT, ct.c_int)
        self._bind(self.user, "GetSystemMetrics", ct.c_int, ct.c_int)
        self._bind(self.user, "GetCursorPos", wt.BOOL, ct.POINTER(wt.POINT))
        self._bind(self.user, "SetCursorPos", wt.BOOL, ct.c_int, ct.c_int)
        self._bind(self.user, "SendInput", wt.UINT, wt.UINT, ct.POINTER(Input), ct.c_int)
        self._bind(self.kernel, "OpenProcess", wt.HANDLE, wt.DWORD, wt.BOOL, wt.DWORD)
        self._bind(self.kernel, "QueryFullProcessImageNameW", wt.BOOL, wt.HANDLE, wt.DWORD,
                   wt.LPWSTR, ct.POINTER(wt.DWORD))
        self._bind(self.kernel, "CloseHandle", wt.BOOL, wt.HANDLE)

        self.hwnd = self.user.GetForegroundWindow()
        self.pid = self._pid()
        if self._process_name().casefold() != allowed_executable.casefold():
            raise RuntimeError(f"Focus the {allowed_executable} window before the countdown ends")
        self.capture_buffer = None
        self.stopped = Event()
        self.focus_lost = Event()
        self.closed = Event()
        self.watcher = Thread(target=self._watch_window, daemon=True)
        self.watcher.start()

    @staticmethod
    def _bind(library, name, restype, *argtypes):
        return bind(library, name, restype, *argtypes)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed.set()
        self.watcher.join()
        if self.capture_buffer is not None:
            self.capture_buffer.close()

    def _pid(self):
        pid = wt.DWORD()
        if not self.hwnd or not self.user.GetWindowThreadProcessId(self.hwnd, ct.byref(pid)):
            raise RuntimeError("The foreground window could not be identified")
        return pid.value

    def _process_name(self):
        process = self.kernel.OpenProcess(0x1000, False, self.pid)
        if not process:
            raise ct.WinError(ct.get_last_error())
        try:
            path = ct.create_unicode_buffer(32768)
            size = wt.DWORD(len(path))
            if not self.kernel.QueryFullProcessImageNameW(process, 0, path, ct.byref(size)):
                raise ct.WinError(ct.get_last_error())
            return Path(path.value).name
        finally:
            self.kernel.CloseHandle(process)

    def _watch_window(self):
        while not self.closed.is_set():
            if self.user.GetAsyncKeyState(VK_F12) & 0x8000:
                self.stopped.set()
                return
            if self.user.GetForegroundWindow() != self.hwnd:
                self.focus_lost.set()
                return
            self.closed.wait(0.025)

    def check_focus(self):
        if self.stopped.is_set() or self.user.GetAsyncKeyState(VK_F12) & 0x8000:
            raise InterruptedError("Stopped with F12")
        if self.focus_lost.is_set() or self.user.GetForegroundWindow() != self.hwnd or self._pid() != self.pid:
            raise RuntimeError("Client lost focus. Start a new session after refocusing it.")

    def capture(self):
        bounds = self.bounds()
        left, top, right, bottom = bounds
        size = right - left, bottom - top
        if self.capture_buffer is not None and self.capture_buffer.size != size:
            self.capture_buffer.close()
            self.capture_buffer = None
        if self.capture_buffer is None:
            self.capture_buffer = DesktopCapture(self.user, size)
        image = self.capture_buffer.read(left, top)
        if self.bounds() != bounds:
            raise RuntimeError("Client moved during capture")
        if not any(low != high for low, high in image.resize((32, 18)).getextrema()):
            raise RuntimeError("The capture is flat. Switch Hearthstone to windowed mode.")
        return bounds, image

    def bounds(self):
        self.check_focus()
        rect = wt.RECT()
        origin = wt.POINT()
        if not self.user.GetClientRect(self.hwnd, ct.byref(rect)) or not self.user.ClientToScreen(
                self.hwnd, ct.byref(origin)):
            raise ct.WinError(ct.get_last_error())
        left, top = origin.x, origin.y
        right, bottom = left + rect.right, top + rect.bottom
        sx, sy, sw, sh = (self.user.GetSystemMetrics(i) for i in (76, 77, 78, 79))
        if rect.right < 320 or rect.bottom < 240 or not (
                sx <= left < right <= sx + sw and sy <= top < bottom <= sy + sh):
            raise RuntimeError("Keep the full client area visible on the desktop")
        return left, top, right, bottom

    @staticmethod
    def _screen_point(bounds, point):
        left, top, right, bottom = bounds
        return (left + round(point[0] * (right - left - 1) / 1000),
                top + round(point[1] * (bottom - top - 1) / 1000))

    def _check_point(self, x, y):
        hit = self.user.WindowFromPoint(wt.POINT(x, y))
        if hit != self.hwnd and (not hit or self.user.GetAncestor(hit, 2) != self.hwnd):
            raise RuntimeError("Another window covers the selected point in the client")

    def _send(self, *events):
        inputs = (Input * len(events))(*events)
        if self.user.SendInput(len(inputs), inputs, ct.sizeof(Input)) != len(inputs):
            raise RuntimeError("Windows rejected input (check the desktop and process privileges)")

    def _mouse(self, flags):
        self._send(Input(0, InputData(mouse=MouseInput(flags=flags))))

    def apply(self, bounds, point=None, destination=None, key=None):
        if self.bounds() != bounds:
            raise RuntimeError("Client size or position changed before input")
        if any(self.user.GetAsyncKeyState(vk) & 0x8000 for vk in (1, 2, 4, 16, 17, 18, 91, 92)):
            raise RuntimeError("A mouse button or modifier is held down")
        if key is not None:
            if self.user.GetAsyncKeyState(key) & 0x8000:
                raise RuntimeError("The configured shortcut key is already held down")
            self.check_focus()
            self._send(Input(1, InputData(keyboard=KeyboardInput(key=key))))
            try:
                sleep(0.032)
            finally:
                self._send(Input(1, InputData(keyboard=KeyboardInput(key=key, flags=KEY_UP))))
            return

        x, y = self._screen_point(bounds, point)
        if destination:
            end_x, end_y = self._screen_point(bounds, destination)
            self._check_point(end_x, end_y)
        self._check_point(x, y)
        self._move(x, y)
        self._check_cursor(x, y)
        self._mouse(MOUSE_DOWN)
        try:
            sleep(0.035)
            if destination:
                for step in range(1, 7):
                    self._move(round(x + (end_x - x) * step / 6),
                               round(y + (end_y - y) * step / 6))
                    sleep(0.012)
                x, y = end_x, end_y
                sleep(0.015)
            self._check_cursor(x, y)
            self._check_point(x, y)
        finally:
            self._mouse(MOUSE_UP)

    def _move(self, x, y):
        self.check_focus()
        if not self.user.SetCursorPos(x, y):
            raise ct.WinError(ct.get_last_error())

    def _check_cursor(self, x, y):
        self.check_focus()
        cursor = wt.POINT()
        if not self.user.GetCursorPos(ct.byref(cursor)):
            raise ct.WinError(ct.get_last_error())
        if abs(cursor.x - x) > 3 or abs(cursor.y - y) > 3:
            raise RuntimeError("The mouse moved during input")
