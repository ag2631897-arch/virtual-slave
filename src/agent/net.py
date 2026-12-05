"""HTTP client with private-address blocking, plus HTML-to-text extraction."""

from __future__ import annotations

import ipaddress
import socket
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Protocol
from urllib.parse import urlencode, urlsplit

from agent import __version__

USER_AGENT = f"agent/{__version__} (terminal research assistant)"
DEFAULT_TIMEOUT = 20.0
DEFAULT_MAX_BYTES = 2_000_000
Resolver = Callable[..., list[Any]]


class UrlBlocked(Exception):
    """Raised when a URL is not allowed (bad scheme or a private/local address)."""


@dataclass(frozen=True)
class HttpResponse:
    status: int
    url: str
    content_type: str
    text: str


class HttpClient(Protocol):
    def get(
        self,
        url: str,
        *,
        params: dict[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> HttpResponse: ...


def _ip_blocked(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return not ip.is_global or ip.is_multicast


def check_url(url: str, resolve: Resolver | None = None) -> None:
    """Raise UrlBlocked unless url is http(s) and every resolved address is public."""
    resolver = resolve or socket.getaddrinfo
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise UrlBlocked(f"Only http and https URLs are allowed, got {parts.scheme or 'none'!r}.")
    host = parts.hostname
    if not host:
        raise UrlBlocked("URL has no host.")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        addresses = [literal]
    else:
        port = parts.port or (443 if parts.scheme == "https" else 80)
        try:
            infos = resolver(host, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise UrlBlocked(f"Could not resolve host {host!r}: {exc}") from exc
        addresses = [ipaddress.ip_address(info[4][0].split("%")[0]) for info in infos]
    for address in addresses:
        if _ip_blocked(address):
            raise UrlBlocked(f"{host} resolves to a private or local address ({address}).")


def check_browser_url(
    url: str,
    allowed_domains: tuple[str, ...] = (),
    resolve: Resolver | None = None,
) -> None:
    """Validate a URL for the sandboxed browser: public http(s) + optional domain allowlist."""
    check_url(url, resolve=resolve)
    if not allowed_domains:
        return
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    if not any(host == d or host.endswith(f".{d}") for d in allowed_domains):
        allowed = ", ".join(allowed_domains)
        raise UrlBlocked(f"Host {host!r} is not in browser_allowed_domains ({allowed}).")


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, resolve: Resolver) -> None:
        self._resolve = resolve

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        check_url(newurl, self._resolve)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class UrllibHttp:
    """Standard-library HTTP client. Checks the URL and every redirect target first."""

    def __init__(self, resolve: Resolver = socket.getaddrinfo) -> None:
        self._resolve = resolve

    def get(
        self,
        url: str,
        *,
        params: dict[str, str] | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ) -> HttpResponse:
        if params:
            url = f"{url}{'&' if '?' in url else '?'}{urlencode(params)}"
        check_url(url, self._resolve)
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
                "Accept-Language": "en",
            },
        )
        opener = urllib.request.build_opener(_SafeRedirect(self._resolve))
        try:
            with opener.open(request, timeout=timeout) as resp:
                raw = resp.read(max_bytes)
                status, final_url, headers = resp.status, resp.geturl(), resp.headers
        except urllib.error.HTTPError as exc:
            raw = exc.read(max_bytes) if exc.fp else b""
            status, final_url, headers = exc.code, url, exc.headers
        charset = headers.get_content_charset() or "utf-8"
        try:
            text = raw.decode(charset, errors="replace")
        except LookupError:
            text = raw.decode("utf-8", errors="replace")
        return HttpResponse(status, final_url, headers.get_content_type(), text)


_SKIP_TAGS = {"script", "style", "noscript", "svg", "template", "iframe"}
_BLOCK_TAGS = {
    "p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "header",
    "footer", "nav", "aside", "main", "pre", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6",
}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP_TAGS:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._in_title:
            self.title += data
        else:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    """Return (title, readable text) for an HTML document."""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    text = "\n".join(line for line in lines if line)
    return " ".join(parser.title.split()), text
