"""Web tools: web_search (DuckDuckGo HTML) and fetch_url."""

from __future__ import annotations

from html.parser import HTMLParser
from urllib.parse import parse_qs, unquote, urlsplit

from agent.context import ToolContext
from agent.net import UrlBlocked, html_to_text
from agent.registry import Tier, ToolError, ToolResult, tool

DDG_URL = "https://html.duckduckgo.com/html/"
FETCH_LIMIT = 20_000
TEXT_TYPES = ("text/plain", "text/markdown", "text/csv", "application/json", "application/xml")


class _DuckDuckGoParser(HTMLParser):
    """Collects title, url and snippet from DuckDuckGo's HTML results page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._field: str | None = None
        self._tag = ""
        self._depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._field is not None:
            if tag == self._tag:
                self._depth += 1
            return
        classes = (dict(attrs).get("class") or "").split()
        if tag == "a" and "result__a" in classes:
            self.results.append({"title": "", "url": dict(attrs).get("href") or "", "snippet": ""})
            self._start("title", tag)
        elif "result__snippet" in classes and self.results:
            self._start("snippet", tag)

    def _start(self, field: str, tag: str) -> None:
        self._field, self._tag, self._depth = field, tag, 0

    def handle_endtag(self, tag: str) -> None:
        if self._field is None or tag != self._tag:
            return
        if self._depth:
            self._depth -= 1
        else:
            self._field = None

    def handle_data(self, data: str) -> None:
        if self._field is not None:
            self.results[-1][self._field] += data


def _decode_ddg_url(href: str) -> str:
    if href.startswith("//"):
        href = "https:" + href
    parts = urlsplit(href)
    if parts.path.startswith("/l/"):
        target = parse_qs(parts.query).get("uddg")
        if target:
            return unquote(target[0])
    return href


def parse_duckduckgo(html: str) -> list[dict[str, str]]:
    """Return clean search results (ads removed) from a DuckDuckGo HTML page."""
    parser = _DuckDuckGoParser()
    parser.feed(html)
    results = []
    for item in parser.results:
        url = _decode_ddg_url(item["url"])
        if not url.startswith("http") or "duckduckgo.com/y.js" in url:
            continue
        results.append(
            {
                "title": " ".join(item["title"].split()),
                "url": url,
                "snippet": " ".join(item["snippet"].split()),
            }
        )
    return results


@tool(
    name="web_search",
    description=(
        "Search the web and return the top results as title, URL and snippet. Use it to find "
        "sources for research questions or current information, then call fetch_url on the "
        "most relevant links to read them."
    ),
    schema={
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 1, "description": "Search query."},
            "max_results": {
                "type": "integer",
                "minimum": 1,
                "maximum": 10,
                "description": "Number of results to return (default 5).",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    tier=Tier.T0,
)
def web_search(ctx: ToolContext, query: str, max_results: int = 5) -> ToolResult:
    provider = ctx.config.search_provider or "duckduckgo"
    if provider != "duckduckgo":
        raise ToolError(f"Unsupported search_provider {provider!r}; only 'duckduckgo' is built in.")
    try:
        response = ctx.http.get(DDG_URL, params={"q": query})
    except (UrlBlocked, OSError) as exc:
        raise ToolError(f"Search request failed: {exc}") from exc
    if response.status >= 400:
        raise ToolError(f"Search failed with HTTP {response.status}. Try again later.")
    results = parse_duckduckgo(response.text)[:max_results]
    if not results:
        raise ToolError(
            "No results could be read from DuckDuckGo (it may be rate limiting). "
            "Try again later or rephrase the query."
        )
    lines = []
    for number, item in enumerate(results, start=1):
        lines.append(f"{number}. {item['title']}\n   {item['url']}\n   {item['snippet']}")
    return ToolResult.success("\n".join(lines))


@tool(
    name="fetch_url",
    description=(
        "Fetch a public web page and return its readable text with the final URL and title. "
        "Use it to read a source found with web_search or given by the user. Private and local "
        "network addresses are blocked."
    ),
    schema={
        "type": "object",
        "properties": {
            "url": {"type": "string", "minLength": 1, "description": "http or https URL."},
            "max_chars": {
                "type": "integer",
                "minimum": 500,
                "maximum": FETCH_LIMIT,
                "description": f"Max characters of page text to return (default {FETCH_LIMIT}).",
            },
        },
        "required": ["url"],
        "additionalProperties": False,
    },
    tier=Tier.T0,
)
def fetch_url(ctx: ToolContext, url: str, max_chars: int = FETCH_LIMIT) -> ToolResult:
    try:
        response = ctx.http.get(url)
    except UrlBlocked as exc:
        raise ToolError(f"URL blocked: {exc}") from exc
    except OSError as exc:
        raise ToolError(f"Could not fetch {url}: {exc}") from exc
    if response.status >= 400:
        raise ToolError(f"HTTP {response.status} fetching {url}.")
    ctype = response.content_type.lower()
    if ctype in ("text/html", "application/xhtml+xml"):
        title, text = html_to_text(response.text)
    elif ctype.startswith("text/") or ctype in TEXT_TYPES or ctype.endswith("+json"):
        title, text = "", response.text
    else:
        raise ToolError(f"Unsupported content type {ctype!r} at {url}; only text pages are read.")
    if len(text) > max_chars:
        text = (
            text[:max_chars]
            + f"\n\n[truncated at {max_chars} of {len(text)} chars; the rest was not returned.]"
        )
    header = f"URL: {response.url}\nTitle: {title or '(none)'}\n\n"
    return ToolResult.success(header + text)
