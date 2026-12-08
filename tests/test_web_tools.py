from __future__ import annotations

import httpx
import pytest

from llm_talk.web_tools import (
    extract_html_text,
    fetch_webpage,
    parse_ddg_html,
    search_web,
    validate_public_url,
)


def test_parse_ddg_html_unwraps_redirect_urls():
    sample_html = """
    <html><body>
      <div class="result">
        <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Farticle&amp;rut=123">
          Example Article Title
        </a>
        <a class="result__snippet">A concise summary about quantum computing.</a>
      </div>
    </body></html>
    """
    results = parse_ddg_html(sample_html)
    assert len(results) == 1
    assert results[0]["title"] == "Example Article Title"
    assert results[0]["url"] == "https://example.org/article"
    assert "quantum computing" in results[0]["snippet"]


def test_extract_html_text_strips_scripts_and_styles():
    html = """
    <html>
      <head>
        <title>Test Page</title>
        <style>body { color: red; }</style>
        <script>alert('hidden');</script>
      </head>
      <body>
        <h1>Main Heading</h1>
        <p>Hello <b>world</b> from the web.</p>
      </body>
    </html>
    """
    title, text = extract_html_text(html)
    assert title == "Test Page"
    assert "Main Heading" in text
    assert "Hello world from the web." in text
    assert "alert" not in text
    assert "color: red" not in text


@pytest.mark.asyncio
async def test_validate_public_url_blocks_local_and_private_targets():
    for bad in [
        "file:///etc/passwd",
        "http://127.0.0.1:11434/api/tags",
        "http://localhost:8765/",
        "http://192.168.1.1/admin",
        "http://10.0.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
    ]:
        ok, reason = await validate_public_url(bad)
        assert not ok, f"Expected {bad} to be blocked"
        assert reason


@pytest.mark.asyncio
async def test_search_web_falls_back_to_wikipedia_when_ddg_blocked():
    def handler(request: httpx.Request) -> httpx.Response:
        if "duckduckgo.com" in str(request.url):
            return httpx.Response(202, text="challenge")
        if "en.wikipedia.org" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "query": {
                        "search": [
                            {
                                "title": "Alan Turing",
                                "snippet": "English mathematician and <span>computer scientist</span>.",
                            }
                        ]
                    }
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        out = await search_web("Alan Turing", max_results=3, client=client)

    assert "via Wikipedia" in out
    assert "Alan Turing" in out
    assert "https://en.wikipedia.org/wiki/Alan_Turing" in out
    assert "computer scientist" in out


@pytest.mark.asyncio
async def test_fetch_webpage_extracts_clean_text():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text="<html><head><title>Voyager 1</title></head><body><p>Interstellar probe.</p></body></html>",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        out = await fetch_webpage("https://example.org/voyager", client=client, skip_dns_check=True)

    assert "Title: Voyager 1" in out
    assert "Interstellar probe." in out
