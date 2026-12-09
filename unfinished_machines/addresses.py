"""Where a key or token may be sent: https, or plain http to a host on a local network.

Every request in the package that carries a key or token checks its address here, and none
follows a redirect: the key and the content go to the address given, or nowhere.
"""

from __future__ import annotations

import ipaddress
import os
from urllib.parse import urlsplit, urlunsplit

_LOCAL_NETS = tuple(ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "::1/128", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
    "169.254.0.0/16", "fc00::/7"))


def env_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def local_host(host: str) -> bool:
    """True for a host whose traffic does not cross the internet: localhost, a loopback or
    private address, a name with no dot (a container or service), or a name under .local or
    .internal."""
    host = (host or "").strip("[]").rstrip(".").lower()
    if not host:
        return False
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return True
    try:
        ip = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        return "." not in host and ":" not in host
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return any(ip in net for net in _LOCAL_NETS if net.version == ip.version)


def allowed_url(url: str, allow_http: bool | None = False) -> bool:
    """True if a key and content may be sent to `url`: https, or http to a local host, or
    any http when it is allowed. `allow_http=None` reads UM_ALLOW_HTTP."""
    if allow_http is None:
        allow_http = env_on("UM_ALLOW_HTTP")
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname or ""
    except ValueError:
        return False
    if not host:
        return False
    if parts.scheme == "https":
        return True
    return parts.scheme == "http" and (allow_http or local_host(host))


def refused_message(url: str, what: str = "the endpoint") -> str:
    return (f"{what} {shown(url)} is not https and its host is not local, so no key is sent "
            f"to it. Use https, or set UM_ALLOW_HTTP=1 if this network is private")


def shown(url: str) -> str:
    """A URL for a message, without any user name or password in it."""
    try:
        parts = urlsplit(url)
        if "@" in parts.netloc:
            parts = parts._replace(netloc=parts.netloc.rsplit("@", 1)[1])
        return urlunsplit(parts)
    except ValueError:
        return "(an address that cannot be read)"
