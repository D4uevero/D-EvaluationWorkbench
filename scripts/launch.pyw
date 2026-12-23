"""Start the workbench from its project-local Windows shortcut."""

from contextlib import redirect_stderr, redirect_stdout
import os
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parents[1]


def start():
    os.chdir(PROJECT)
    os.environ["PCB_EVALUATION_HOME"] = str(PROJECT)
    sys.path.insert(0, str(PROJECT / "src"))

    from pcb_evaluation.desktop import main

    return main()


def show_startup_error():
    from ctypes import windll
    from traceback import format_exc

    log = PROJECT / "runtime" / "startup-error.log"
    details = format_exc()
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(details, encoding="utf-8")
        details = f"错误记录：{log}"
    except OSError:
        pass
    windll.user32.MessageBoxW(None, f"请运行 setup_environment.bat 检查环境。\n\n{details}", "PCB 工作台启动失败", 0x10)


if __name__ == "__main__":
    if sys.stderr is not None:
        raise SystemExit(start())
    try:
        with open(os.devnull, "w", encoding="utf-8") as stream, redirect_stdout(stream), redirect_stderr(stream):
            exit_code = start()
    except Exception:
        show_startup_error()
        exit_code = 1
    raise SystemExit(exit_code)
