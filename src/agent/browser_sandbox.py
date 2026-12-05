"""Ephemeral, isolated Playwright browser with route-level SSRF and domain allowlist blocking."""

from __future__ import annotations

import atexit
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from agent.net import UrlBlocked, check_browser_url
from agent.paths import is_within

VIEWPORT_WIDTH = 1280
VIEWPORT_HEIGHT = 720
MAX_PAGE_TEXT = 14_000
MAX_ELEMENTS = 40
_HOST_CACHE_TTL_SECONDS = 60.0
_ROUTED_SCHEMES_RE = re.compile(r"^(?:https?|file|ftp|ws|wss)://", re.IGNORECASE)

_EXTRACT_ELEMENTS_JS = """() => {
  const nodes = document.querySelectorAll(
    'a[href], button, input, textarea, select, [role="button"], [role="link"]'
  );
  const out = [];
  for (const el of nodes) {
    if (out.length >= 40) break;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) continue;
    const tag = el.tagName.toLowerCase();
    const id = el.id ? '#' + el.id : '';
    const name = el.getAttribute('name') ? `[name="${el.getAttribute('name')}"]` : '';
    const aria = el.getAttribute('aria-label') || '';
    const placeholder = el.getAttribute('placeholder') || '';
    const text = (el.innerText || el.value || aria || placeholder || '').trim().slice(0, 60);
    let selector = id || (name ? tag + name : '');
    const q = text.slice(0, 30).replace(/"/g, '\\\\"');
    if (!selector && aria) selector = `${tag}[aria-label="${aria.replace(/"/g, '\\\\"')}"]`;
    if (!selector && tag === 'a' && q) selector = `a:has-text("${q}")`;
    if (!selector && tag === 'button' && q) selector = `button:has-text("${q}")`;
    if (!selector) selector = tag;
    out.push({tag, selector, text, href: el.getAttribute('href') || ''});
  }
  return out;
}"""


class BrowserSandboxError(Exception):
    """Raised when a sandboxed browser action cannot be completed."""


@dataclass(frozen=True)
class PageElement:
    tag: str
    selector: str
    text: str
    href: str = ""


@dataclass(frozen=True)
class PageSnapshot:
    url: str
    title: str
    text: str
    elements: tuple[PageElement, ...] = ()

    def format_for_model(self) -> str:
        body = self.text.strip()
        if len(body) > MAX_PAGE_TEXT:
            body = body[:MAX_PAGE_TEXT] + "\n\n[page text truncated]"
        lines = [f"URL: {self.url}", f"Title: {self.title or '(none)'}", "", body or "(empty page)"]
        if self.elements:
            lines.append("\nInteractive elements:")
            for idx, el in enumerate(self.elements[:MAX_ELEMENTS]):
                label = el.text or el.href or "(unlabeled)"
                lines.append(f"  [{idx}] <{el.tag}> {el.selector} — {label}")
        return "\n".join(lines)


class BrowserBackend(Protocol):
    """Interface for the isolated browser. Tests use FakeBrowser."""

    def current_url(self) -> str: ...
    def open(self, url: str, wait_ms: int = 500) -> PageSnapshot: ...
    def read(self, selector: str | None = None) -> PageSnapshot: ...
    def screenshot(self, path: Path, full_page: bool = False) -> tuple[int, int]: ...
    def click(self, selector: str) -> PageSnapshot: ...
    def type_text(self, selector: str, text: str, submit: bool = False) -> PageSnapshot: ...
    def close(self) -> None: ...


class PlaywrightBrowser:
    """Runs an ephemeral browser context isolated from the user's real browser profile."""

    def __init__(
        self,
        *,
        sandbox_dir: Path,
        allowed_domains: tuple[str, ...] = (),
        headless: bool = True,
    ) -> None:
        self.sandbox_dir = sandbox_dir.resolve()
        self.allowed_domains = allowed_domains
        self.headless = headless
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._host_cache: dict[tuple[str, str, int], tuple[float, bool]] = {}
        atexit.register(self.close)

    def _ensure_page(self) -> Any:
        if self._page is not None:
            return self._page
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise BrowserSandboxError(
                "Playwright is not installed. Run: pip install -e \".[dev]\""
            ) from exc

        self._pw = sync_playwright().start()
        self._browser = self._launch_browser()
        self._context = self._browser.new_context(
            viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
            accept_downloads=False,
            ignore_https_errors=False,
        )
        self._context.route(_ROUTED_SCHEMES_RE, self._route_guard)
        self._page = self._context.new_page()
        self._page.set_default_timeout(15_000)
        return self._page

    def _launch_browser(self) -> Any:
        errors: list[str] = []
        # Prefer installed Edge/Chrome (no extra download), else Playwright Chromium
        for channel in ("msedge", "chrome", None):
            kwargs: dict[str, Any] = {
                "headless": self.headless,
                "args": ["--disable-quic"],
            }
            if channel is not None:
                kwargs["channel"] = channel
            try:
                return self._pw.chromium.launch(**kwargs)
            except Exception as exc:
                errors.append(f"{channel or 'chromium'}: {exc}")
        raise BrowserSandboxError(
            "Could not launch an isolated browser (tried Edge, Chrome, Chromium). "
            "Run 'python -m playwright install chromium' or ensure Edge/Chrome is installed. "
            f"Details: {errors[-1]}"
        )

    def _url_allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        host = (parts.hostname or "").lower()
        if scheme not in ("http", "https") or not host:
            return False
        port = parts.port or (443 if scheme == "https" else 80)
        key = (scheme, host, port)
        now = time.monotonic()
        cached = self._host_cache.get(key)
        if cached is not None and now - cached[0] < _HOST_CACHE_TTL_SECONDS:
            return cached[1]
        try:
            check_browser_url(url, self.allowed_domains)
            allowed = True
        except UrlBlocked:
            allowed = False
        self._host_cache[key] = (now, allowed)
        return allowed

    def _route_guard(self, route: Any) -> None:
        url = route.request.url
        if url in ("about:blank", "about:srcdoc"):
            route.continue_()
            return
        resource_type = getattr(route.request, "resource_type", "document")
        if resource_type != "document" and url.startswith(("data:", "blob:")):
            route.continue_()
            return
        if not self._url_allowed(url):
            route.abort("blockedbyclient")
            return
        route.continue_()

    def current_url(self) -> str:
        if self._page is None:
            return "(no page open)"
        return str(self._page.url)

    def _snapshot(self, selector: str | None = None) -> PageSnapshot:
        page = self._page
        if page is None:
            raise BrowserSandboxError("No browser page is open. Call browser_open first.")
        try:
            if selector:
                text = page.locator(selector).first.inner_text(timeout=5_000)
            else:
                text = page.evaluate(
                    "() => (document.body && document.body.innerText) || ''"
                )
        except Exception as exc:
            raise BrowserSandboxError(f"Could not read page text: {exc}") from exc
        try:
            raw_els = page.evaluate(_EXTRACT_ELEMENTS_JS)
        except Exception:
            raw_els = []
        elements = tuple(
            PageElement(
                tag=str(item.get("tag", "")),
                selector=str(item.get("selector", "")),
                text=str(item.get("text", "")),
                href=str(item.get("href", "")),
            )
            for item in (raw_els or [])
        )
        try:
            title = str(page.title())
        except Exception:
            title = ""
        return PageSnapshot(
            url=str(page.url),
            title=title,
            text=str(text),
            elements=elements,
        )

    def open(self, url: str, wait_ms: int = 500) -> PageSnapshot:
        try:
            check_browser_url(url, self.allowed_domains)
        except UrlBlocked as exc:
            raise BrowserSandboxError(f"URL blocked: {exc}") from exc
        page = self._ensure_page()
        try:
            page.goto(url, wait_until="commit", timeout=20_000)
        except Exception as exc:
            raise BrowserSandboxError(f"Navigation to {url} failed: {exc}") from exc
        try:
            page.wait_for_load_state("domcontentloaded", timeout=15_000)
        except Exception:
            # Streaming SPAs (e.g. YouTube) render usable DOM before domcontentloaded fires
            pass
        if wait_ms > 0:
            page.wait_for_timeout(wait_ms)
        return self._snapshot()

    def read(self, selector: str | None = None) -> PageSnapshot:
        return self._snapshot(selector)

    def screenshot(self, path: Path, full_page: bool = False) -> tuple[int, int]:
        page = self._page
        if page is None:
            raise BrowserSandboxError("No browser page is open. Call browser_open first.")
        shots_dir = (self.sandbox_dir / "screenshots").resolve()
        resolved = path.resolve()
        if not is_within(resolved, shots_dir):
            raise BrowserSandboxError(f"Screenshot path {resolved} escapes {shots_dir}.")
        resolved.parent.mkdir(parents=True, exist_ok=True)
        try:
            page.screenshot(
                path=str(resolved),
                full_page=full_page,
                animations="disabled",
                timeout=10_000,
            )
        except Exception:
            # Fallback via CDP when a site stalls Playwright's webfont-readiness check
            try:
                import base64

                cdp = self._context.new_cdp_session(page)
                data = cdp.send("Page.captureScreenshot", {"format": "png"})
                resolved.write_bytes(base64.b64decode(data["data"]))
            except Exception as exc:
                raise BrowserSandboxError(f"Screenshot failed: {exc}") from exc
        return (VIEWPORT_WIDTH, VIEWPORT_HEIGHT)

    def click(self, selector: str) -> PageSnapshot:
        page = self._page
        if page is None:
            raise BrowserSandboxError("No browser page is open. Call browser_open first.")
        try:
            page.locator(selector).first.click(timeout=10_000)
            page.wait_for_timeout(400)
        except Exception as exc:
            raise BrowserSandboxError(f"Click on {selector!r} failed: {exc}") from exc
        return self._snapshot()

    def type_text(self, selector: str, text: str, submit: bool = False) -> PageSnapshot:
        page = self._page
        if page is None:
            raise BrowserSandboxError("No browser page is open. Call browser_open first.")
        try:
            loc = page.locator(selector).first
            loc.fill(text, timeout=10_000)
            if submit:
                loc.press("Enter", timeout=5_000)
                page.wait_for_timeout(500)
        except Exception as exc:
            raise BrowserSandboxError(f"Typing into {selector!r} failed: {exc}") from exc
        return self._snapshot()

    def close(self) -> None:
        for obj in (self._context, self._browser, self._pw):
            if obj is not None:
                try:
                    obj.close() if hasattr(obj, "close") else obj.stop()
                except Exception:
                    pass
        self._page = None
        self._context = None
        self._browser = None
        self._pw = None
