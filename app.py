"""Start CeSR Model Studio: python app.py (no frontend build step)."""
from __future__ import annotations

import argparse
import threading
import webbrowser

import uvicorn
from paretosignal.studio.server import create_app

app = create_app()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Choose a local port from 1024 to 65535.")
    url = f"http://127.0.0.1:{args.port}"
    print(f"CeSR Model Studio — {url}\nKeep this terminal open while using the app.", flush=True)
    if not args.no_browser:
        timer = threading.Timer(1.5, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()
    uvicorn.run(app, host="127.0.0.1", port=args.port)
