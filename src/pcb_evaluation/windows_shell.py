"""Give the running workbench and its Windows shortcut the same taskbar identity."""

from ctypes import (
    HRESULT, POINTER, WINFUNCTYPE, Structure, byref, c_ubyte, c_void_p, oledll, windll,
)
from ctypes.wintypes import DWORD, HWND, LPCWSTR, LPWSTR, ULONG, WORD
from pathlib import Path
from subprocess import list2cmdline
import sys
from uuid import UUID


APP_USER_MODEL_ID = "PCBWorkbench.DataAndEvaluation"
_GUID = c_ubyte * 16
_IID_PROPERTY_STORE = _GUID.from_buffer_copy(UUID("886d8eeb-8cf2-4446-8d02-cdba1dbdcf99").bytes_le)


class _PropertyKey(Structure):
    _fields_ = [("format_id", _GUID), ("property_id", DWORD)]


class _PropVariant(Structure):
    _fields_ = [("type", WORD), ("reserved", WORD * 3), ("string", LPWSTR), ("padding", c_void_p)]


_APP_MODEL_FORMAT = _GUID.from_buffer_copy(UUID("9f4c2855-9f79-4b39-a8d0-e1d42de1d5f3").bytes_le)
_RELAUNCH_COMMAND = 2
_RELAUNCH_ICON = 3
_RELAUNCH_DISPLAY_NAME = 4
_APP_ID = 5
_release = WINFUNCTYPE(ULONG)(2, "IUnknown.Release")
_set_value = WINFUNCTYPE(HRESULT, POINTER(_PropertyKey), POINTER(_PropVariant))(6, "IPropertyStore.SetValue")
_commit = WINFUNCTYPE(HRESULT)(7, "IPropertyStore.Commit")


def _set_string_property(store, property_id, text):
    key = _PropertyKey(_APP_MODEL_FORMAT, property_id)
    value = _PropVariant(type=31, string=text)  # VT_LPWSTR
    _set_value(store, byref(key), byref(value))


def set_process_app_id():
    set_app_id = oledll.shell32.SetCurrentProcessExplicitAppUserModelID
    set_app_id.argtypes = [LPCWSTR]
    set_app_id(APP_USER_MODEL_ID)


def set_window_taskbar_properties(hwnd, icon_path):
    # The project shortcut can live outside the Start menu. Supply its icon and
    # launch details on the window so the taskbar can use them directly.
    executable = Path(sys.executable)
    windowed_python = executable.with_name("pythonw.exe")
    if executable.name.lower() == "python.exe" and windowed_python.is_file():
        executable = windowed_python
    command = list2cmdline([str(executable), *sys.orig_argv[1:]])

    store = c_void_p()
    get_store = oledll.shell32.SHGetPropertyStoreForWindow
    get_store.argtypes = [HWND, POINTER(_GUID), POINTER(c_void_p)]
    get_store(hwnd, byref(_IID_PROPERTY_STORE), byref(store))
    try:
        _set_string_property(store, _RELAUNCH_COMMAND, command)
        _set_string_property(store, _RELAUNCH_ICON, f"{icon_path},0")
        _set_string_property(store, _RELAUNCH_DISPLAY_NAME, "PCB Workbench")
        _set_string_property(store, _APP_ID, APP_USER_MODEL_ID)
    finally:
        _release(store)


def set_shortcut_app_id(path):
    initialize = oledll.ole32.CoInitializeEx
    initialize.argtypes = [c_void_p, DWORD]
    initialize(None, 2)  # COINIT_APARTMENTTHREADED
    try:
        store = c_void_p()
        get_store = oledll.shell32.SHGetPropertyStoreFromParsingName
        get_store.argtypes = [LPCWSTR, c_void_p, DWORD, POINTER(_GUID), POINTER(c_void_p)]
        get_store(path, None, 2, byref(_IID_PROPERTY_STORE), byref(store))  # GPS_READWRITE
        try:
            _set_string_property(store, _APP_ID, APP_USER_MODEL_ID)
            _commit(store)
        finally:
            _release(store)
    finally:
        windll.ole32.CoUninitialize()


if __name__ == "__main__":
    set_shortcut_app_id(sys.argv[1])
