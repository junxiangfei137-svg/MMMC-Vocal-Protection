"""One-click launcher for MMMC Vocal Cloning Defense Web Studio."""

from __future__ import annotations

import socket
import sys
import threading
import time
from pathlib import Path
import webbrowser

import uvicorn

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def find_available_port(preferred: int = 8000, max_tries: int = 10) -> int:
    for port in range(preferred, preferred + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred


def main() -> None:
    port = find_available_port(8000)
    url = f"http://127.0.0.1:{port}"

    print("=" * 60, flush=True)
    print("  My Music My Choice (MMMC) 歌声抗克隆主动防御系统启动中...", flush=True)
    print(f"  本地浏览器访问地址: {url}", flush=True)
    print("  提示: 关闭此窗口或按 Ctrl+C 即可停止服务", flush=True)
    print("=" * 60, flush=True)

    def _open_browser() -> None:
        time.sleep(1.5)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_open_browser, daemon=True).start()
    uvicorn.run("app.server:app", host="127.0.0.1", port=port, log_level="info")


if __name__ == "__main__":
    main()
