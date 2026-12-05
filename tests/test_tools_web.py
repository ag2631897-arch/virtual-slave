"""web_search and fetch_url with canned responses; URL blocking without network."""

from __future__ import annotations

import socket
from dataclasses import replace

import pytest

from agent.context import ToolContext
from agent.net import HttpResponse, UrlBlocked, UrllibHttp, _SafeRedirect, check_url, html_to_text
from agent.registry import Registry, ToolCall
from agent.tools.web import DDG_URL, parse_duckduckgo
from tests.fakes import FakeHttp, html_response

DDG_PAGE = """
<html><body>
<div class="result results_links">
  <h2 class="result__title">
    <a rel="nofollow" class="result__a"
       href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2F&amp;rut=abc">
       Python <b>3</b> docs</a>
  </h2>
  <a class="result__snippet" href="#">The official <b>Python</b> documentation.</a>
</div>
<div class="result">
  <a class="result__a" href="https://duckduckgo.com/y.js?ad=1">Sponsored</a>
  <a class="result__snippet">An ad.</a>
</div>
<div class="result">
  <a class="result__a" href="https://peps.python.org/pep-0008/">PEP 8</a>
  <div class="result__snippet">Style guide for Python code.</div>
</div>
</body></html>
"""


def run(registry: Registry, ctx: ToolContext, name: str, **args):
    return registry.run(ToolCall(id="1", name=name, input=args), ctx)


def fake_resolver(mapping: dict[str, str]):
    def resolve(host, port, type=0):  # noqa: A002
        if host not in mapping:
            raise socket.gaierror("unknown host")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (mapping[host], port))]

    return resolve


def test_parse_duckduckgo_decodes_links_and_skips_ads() -> None:
    results = parse_duckduckgo(DDG_PAGE)
    assert results == [
        {
            "title": "Python 3 docs",
            "url": "https://docs.python.org/3/",
            "snippet": "The official Python documentation.",
        },
        {
            "title": "PEP 8",
            "url": "https://peps.python.org/pep-0008/",
            "snippet": "Style guide for Python code.",
        },
    ]


def test_web_search_formats_results(registry, ctx, http: FakeHttp) -> None:
    http.responses[DDG_URL] = html_response(DDG_URL, DDG_PAGE)
    result = run(registry, ctx, "web_search", query="python docs", max_results=1)
    assert result.ok
    assert "1. Python 3 docs\n   https://docs.python.org/3/" in result.content
    assert "PEP 8" not in result.content
    assert http.requests == [(DDG_URL, {"q": "python docs"})]


def test_web_search_no_results_is_error(registry, ctx, http: FakeHttp) -> None:
    http.responses[DDG_URL] = html_response(DDG_URL, "<html>challenge</html>", status=202)
    result = run(registry, ctx, "web_search", query="x")
    assert not result.ok and "No results" in result.content


def test_web_search_unknown_provider(registry, ctx) -> None:
    ctx.config = replace(ctx.config, search_provider="bing")
    result = run(registry, ctx, "web_search", query="x")
    assert not result.ok and "Unsupported search_provider" in result.content


def test_fetch_url_returns_text(registry, ctx, http: FakeHttp) -> None:
    page = (
        "<html><head><title>Hello</title><style>p{}</style></head>"
        "<body><script>alert(1)</script><h1>Head</h1><p>Body text.</p></body></html>"
    )
    http.responses["https://example.com"] = html_response("https://example.com/final", page)
    result = run(registry, ctx, "fetch_url", url="https://example.com/page")
    assert result.ok
    assert result.content.startswith("URL: https://example.com/final\nTitle: Hello")
    assert "Head\nBody text." in result.content
    assert "alert" not in result.content


def test_fetch_url_truncates(registry, ctx, http: FakeHttp) -> None:
    http.responses["https://example.com"] = HttpResponse(
        200, "https://example.com", "text/plain", "y" * 5000
    )
    result = run(registry, ctx, "fetch_url", url="https://example.com", max_chars=1000)
    assert "[truncated at 1000 of 5000 chars" in result.content


def test_fetch_url_errors(registry, ctx, http: FakeHttp) -> None:
    http.responses["https://a.test"] = html_response("https://a.test", "", status=404)
    http.responses["https://b.test"] = HttpResponse(200, "https://b.test", "image/png", "")
    http.responses["https://c.test"] = ConnectionError("refused")
    assert "HTTP 404" in run(registry, ctx, "fetch_url", url="https://a.test").content
    assert "Unsupported content type" in run(registry, ctx, "fetch_url", url="https://b.test").content
    assert "Could not fetch" in run(registry, ctx, "fetch_url", url="https://c.test").content


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://10.1.2.3/admin",
        "http://169.254.169.254/latest/meta-data",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://192.168.0.10/",
        "file:///etc/passwd",
        "ftp://example.com/",
        "http:///nohost",
    ],
)
def test_check_url_blocks_private_and_bad_schemes(url: str) -> None:
    with pytest.raises(UrlBlocked):
        check_url(url, resolve=fake_resolver({}))


def test_check_url_resolves_hostnames() -> None:
    resolver = fake_resolver({"intranet.test": "10.0.0.5", "public.test": "93.184.216.34"})
    with pytest.raises(UrlBlocked, match="private or local"):
        check_url("https://intranet.test/", resolve=resolver)
    check_url("https://public.test/", resolve=resolver)
    with pytest.raises(UrlBlocked, match="Could not resolve"):
        check_url("https://unknown.test/", resolve=resolver)


def test_fetch_url_blocks_loopback_with_real_client(registry, ctx) -> None:
    ctx.http = UrllibHttp(resolve=fake_resolver({"localhost": "127.0.0.1"}))
    result = run(registry, ctx, "fetch_url", url="http://localhost:8080/")
    assert not result.ok and "URL blocked" in result.content


def test_redirect_to_private_address_is_blocked() -> None:
    handler = _SafeRedirect(fake_resolver({}))
    with pytest.raises(UrlBlocked):
        handler.redirect_request(None, None, 302, "Found", {}, "http://127.0.0.1/secret")


def test_html_to_text_extracts_title_and_blocks() -> None:
    title, text = html_to_text("<title> T </title><div>a</div><p>b <b>c</b></p>")
    assert title == "T"
    assert text == "a\nb c"
