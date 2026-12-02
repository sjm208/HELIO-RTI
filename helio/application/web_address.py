"""The web address a QR code holds, tidied so a phone can open it.  GUI-free.

A QR code is only as good as its address.  A phone cannot open an address
typed twice over (``https://https://…``, from pasting into a box that
already said ``https://``), a bare file path, or ``localhost``, which on the
phone means the phone.  ``tidy_url`` mends what can be mended and says why
the rest will not open.
"""
from __future__ import annotations

import ipaddress
import re


def is_this_computer(host: str) -> bool:
    """True for an address that, typed on a phone, means the phone itself:
    localhost, a loopback address (127.x, ::1) or the unspecified address."""
    host = host.strip("[]").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_unspecified


def tidy_url(text: str) -> tuple[str, str]:
    """(address, problem): the address a phone can open, and why it may not
    open there ("" when it will).  A doubled scheme is undone, a missing
    one added (https), spaces percent-encoded."""
    u = (text or "").strip()
    if not u:
        return "", "Enter the address first."
    if u.startswith(("/", "~")) or re.match(r"^[A-Za-z]:\\", u) or u.lower().startswith("file:"):
        return u, ("That is a file on this computer: a phone cannot open it. Put the export "
                   "on a web site first.")
    # https://https://x, http://https://x, https:// https://x: the last scheme wins
    m = re.match(r"^(?:\s*[a-z][a-z0-9+.-]*://\s*)+", u, re.I)
    if m:
        schemes = re.findall(r"([a-z][a-z0-9+.-]*)://", m.group(0), re.I)
        u = f"{schemes[-1].lower()}://" + u[m.end():]
    else:
        u = "https://" + u
    u = u.replace(" ", "%20")
    host = re.sub(r"^[a-z][a-z0-9+.-]*://", "", u, flags=re.I).split("/")[0].split(":")[0].lower()
    if not host or host == "https" or "." not in host and not is_this_computer(host):
        return u, "That does not look like a web address (it needs a name like example.org)."
    if is_this_computer(host):
        return u, ("localhost is this computer: on a phone it means the phone. Use the "
                   "address where the viewer is published.")
    return u, ""
