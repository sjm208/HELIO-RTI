"""Where the AI features may connect: https anywhere, plain http only to this computer.

    python tests/test_ai_transport.py
"""
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from helio.application import ai  # noqa: E402

PASS = FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(ok), FAIL + (not ok)
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"  {detail}"))


def refused(url):
    try:
        ai._open(urllib.request.Request(url), 1, None)
    except RuntimeError as exc:
        return "Not connecting" in str(exc)
    except Exception:
        return False
    return False


check("a look-alike host is not treated as localhost", refused("http://localhost.example.org/v1"))
check("plain http to another machine is refused", refused("http://example.org/v1"))
check("file:// is refused", refused("file:///etc/passwd"))
check("ftp:// is refused", refused("ftp://example.org/x"))

seen = []
ai._open(urllib.request.Request("https://example.org/v1"), 1, lambda req, t: seen.append(req.full_url))
check("a test opener still receives the request", seen == ["https://example.org/v1"], seen)

# A real server on this computer: an error page must still come back as an error.
import http.server  # noqa: E402
import threading  # noqa: E402
from helio.application.web_address import is_this_computer  # noqa: E402


class _NotFound(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_error(404)

    def log_message(self, *a):
        pass


server = http.server.HTTPServer(("127.0.0.1", 0), _NotFound)
threading.Thread(target=server.serve_forever, daemon=True).start()
try:
    ai._open(urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/missing"), 5, None)
    err = ""
except Exception as exc:  # noqa: BLE001
    err = str(exc)
finally:
    server.shutdown()
check("an http error from the server is reported, not returned as a page", "404" in err, err[:120])

check("localhost, 127.x, ::1 and 0.0.0.0 are this computer",
      all(is_this_computer(h) for h in ("localhost", "127.0.0.1", "127.0.0.2", "::1", "[::1]", "0.0.0.0")))
check("ordinary addresses are not",
      not any(is_this_computer(h) for h in ("example.org", "192.168.1.20", "localhost.example.org")))

print("\n" + "=" * 60)
print(f"Results: {PASS} passed, {FAIL} failed out of {PASS + FAIL} tests")
print("=" * 60)
sys.exit(1 if FAIL else 0)
