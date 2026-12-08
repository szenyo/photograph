"""A tiny local helper behind the "Open in Photos" button on the results page.

A browser page cannot tell the Photos app to show a photo, so the MCP server runs this helper on 127.0.0.1 (random port). The page POSTs
"<token> <uuid>" to it and it asks Photos to show that photo (AppleScript `spotlight`).

Safety: loopback only; a random per-page token that exists only in that page; only the uuids that page was built for; the Host header
must be the loopback address (DNS-rebinding guard); the uuid is passed to osascript as an argument, never spliced into the script;
tokens expire. The helper returns nothing about the library, and the AI agent is not involved at all."""
from __future__ import annotations
import http.server, re, secrets, subprocess, threading, time

TTL = 6 * 3600
UUID = re.compile(r"^[0-9A-Fa-f-]{36}$")
SCRIPT = ('on run argv\n tell application "Photos"\n  activate\n  spotlight (media item id ((item 1 of argv) & "/L0/001"))\n end tell\nend run')

_lock = threading.Lock()
_tokens: dict[str, tuple[set, float]] = {}
_server = None


def _spotlight(uuid: str) -> bool:
    return subprocess.run(["osascript", "-e", SCRIPT, uuid], capture_output=True, timeout=20).returncode == 0


_open = _spotlight          # replaced in tests


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _reply(self, code: int, text: str = ""):
        body = text.encode()
        self.send_response(code)
        self.send_header("Access-Control-Allow-Origin", "*")          # the page is a file:// document
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        port = self.server.server_address[1]
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"): return self._reply(403, "bad host")
        try: raw = self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 200)).decode()
        except Exception: return self._reply(400, "bad request")
        token, _, uuid = raw.strip().partition(" ")
        if not UUID.match(uuid): return self._reply(400, "bad uuid")
        with _lock:
            entry = _tokens.get(token)
            ok = bool(entry) and time.time() < entry[1] and uuid in entry[0]
        if not ok: return self._reply(403, "not allowed")
        try: shown = _open(uuid)
        except Exception: shown = False
        self._reply(200 if shown else 502, "opened" if shown else "Photos could not show it")


def _ensure_server() -> int:
    global _server
    with _lock:
        if _server is None:
            _server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            threading.Thread(target=_server.serve_forever, daemon=True, name="photograph-opener").start()
        return _server.server_address[1]


def register(uuids) -> dict:
    """Allow `uuids` for one results page. Returns {"port", "token"} to embed in that page."""
    port = _ensure_server()
    token = secrets.token_urlsafe(24)
    now = time.time()
    with _lock:
        for t in [t for t, (_, exp) in _tokens.items() if exp < now]: del _tokens[t]
        _tokens[token] = (set(uuids), now + TTL)
    return {"port": port, "token": token}
