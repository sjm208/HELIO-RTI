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

print("\n" + "=" * 60)
print(f"Results: {PASS} passed, {FAIL} failed out of {PASS + FAIL} tests")
print("=" * 60)
sys.exit(1 if FAIL else 0)
