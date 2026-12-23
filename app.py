"""Small local page for trying a note. It only listens on this computer."""
import json
import sys
import threading
import urllib.error
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from compare import compare
from read_note import ITEMS, ask
from rules import alerts, check_crowns

PORT = 8765
PAGE = Path(__file__).with_name("page.html")
MEASURED = Path(__file__).with_name("results") / "measured.json"
PICTURE = Path(__file__).with_name("results") / "crown.png"
ONE_AT_A_TIME = threading.Lock()


def answer(note):
    crowns = check_crowns(ask(note), note)
    measured = json.loads(MEASURED.read_text()) if MEASURED.exists() else {}
    for crown in crowns:
        if crown["tooth"] == measured.get("tooth"):
            for key in ITEMS:
                crown[key]["design"] = compare(key, crown[key], measured)
    return {"crowns": crowns, "alerts": alerts(note), "measured_tooth": measured.get("tooth")}


class Server(ThreadingHTTPServer):
    allow_reuse_address = False            # on Windows this stops two copies sharing the port


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind, code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind if kind.startswith("image") else kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.send(PAGE.read_bytes(), "text/html")
        elif self.path == "/crown.png" and PICTURE.exists():
            self.send(PICTURE.read_bytes(), "image/png")
        else:
            self.send(b"not found", "text/plain", 404)

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        local = self.headers.get("Host") in (f"localhost:{PORT}", f"127.0.0.1:{PORT}")
        if self.path != "/check" or not local or size > 10000 or self.headers.get("Content-Type") != "application/json":
            return self.send(b"{}", "application/json", 400)
        try:
            note = str(json.loads(self.rfile.read(size))["note"])[:1500]
            with ONE_AT_A_TIME:
                result = answer(note)
        except urllib.error.URLError:
            result = {"error": "model"}
        except Exception as e:
            print("error:", repr(e))
            result = {"error": "fail"}
        self.send(json.dumps(result).encode(), "application/json")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError:
        server = None                       # already running: just open the page
    if "--no-browser" not in sys.argv:
        webbrowser.open(f"http://localhost:{PORT}")
    if server:
        print("The page is open in your browser. Close this window to stop it.")
        server.serve_forever()
