from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import socket
from html import unescape
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, urljoin, urlparse

import httpx

from llm_talk.events import ToolAction

WEB_TOOL_NAMES: frozenset[str] = frozenset({"web_search", "fetch_webpage"})

MAX_SEARCH_CHARS = 3500
MAX_PAGE_CHARS = 5000
MAX_DOWNLOAD_BYTES = 512 * 1024
MAX_REDIRECTS = 4
HTTP_TIMEOUT = httpx.Timeout(connect=8.0, read=12.0, write=8.0, pool=8.0)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.5",
    "Accept-Language": "en-US,en;q=0.9,de;q=0.7",
}

# Strictly non-directive read-only internet tools for optional web_access mode.
WEB_ACCESS_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the public web for factual or up-to-date information. "
                "Returns top titles, URLs, and short text snippets."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query string.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Optional number of results to return (1-8, default 5).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_webpage",
            "description": (
                "Fetch a public HTTP/HTTPS webpage and extract its readable plain text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Public http:// or https:// URL to read.",
                    }
                },
                "required": ["url"],
            },
        },
    },
]


def _is_blocked_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def _validate_public_url_sync(url: str) -> tuple[bool, str]:
    """Ensure URL is public http(s) and does not resolve to local/private network addresses."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        return False, "Only http:// and https:// URLs are allowed."
    host = (parsed.hostname or "").strip()
    if not host:
        return False, "URL is missing a hostname."

    lower_host = host.lower()
    if lower_host in ("localhost", "localhost.localdomain") or lower_host.endswith(".local"):
        return False, "Local/internal hostnames are blocked."

    # Direct IP literal check
    try:
        ipaddress.ip_address(host)
        if _is_blocked_ip(host):
            return False, "Private or loopback IP addresses are blocked."
        return True, ""
    except ValueError:
        pass

    # DNS resolution check to prevent SSRF to private LAN/loopback ranges
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        return False, f"Could not resolve hostname '{host}': {exc}"

    ips = {info[4][0] for info in infos if info[4]}
    if not ips:
        return False, f"Hostname '{host}' resolved to no IP addresses."
    for ip in ips:
        if _is_blocked_ip(ip):
            return False, f"Host '{host}' resolves to a private or non-public IP address."
    return True, ""


async def validate_public_url(url: str) -> tuple[bool, str]:
    return await asyncio.to_thread(_validate_public_url_sync, url)


def _decode_ddg_href(href: str) -> str:
    """Unwrap DuckDuckGo redirect links like //duckduckgo.com/l/?uddg=https%3A%2F%2F..."""
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in (parsed.hostname or "") and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg:
            return uddg[0]
    return href


class _DuckDuckGoHTMLParser(HTMLParser):
    """Lightweight stdlib parser for DuckDuckGo's HTML search endpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self._in_title = False
        self._in_snippet = False
        self._current_title: list[str] = []
        self._current_url: str = ""
        self._current_snippet: list[str] = []

    def _flush_pending(self) -> None:
        if self._current_title and self._current_url:
            title = re.sub(r"\s+", " ", unescape("".join(self._current_title))).strip()
            snippet = re.sub(r"\s+", " ", unescape("".join(self._current_snippet))).strip()
            if title and self._current_url.startswith(("http://", "https://")):
                self.results.append(
                    {
                        "title": title,
                        "url": self._current_url,
                        "snippet": snippet,
                    }
                )
        self._current_title = []
        self._current_url = ""
        self._current_snippet = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").split()
        if tag == "a" and "result__a" in cls:
            self._flush_pending()
            self._in_title = True
            self._current_url = _decode_ddg_href(attr_map.get("href") or "")
        elif "result__snippet" in cls:
            self._in_snippet = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title:
            self._in_title = False
        elif self._in_snippet and tag in ("a", "div", "span", "td"):
            self._in_snippet = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._current_title.append(data)
        elif self._in_snippet:
            self._current_snippet.append(data)

    def finalize(self) -> list[dict[str, str]]:
        self._flush_pending()
        return self.results


class _HTMLTextExtractor(HTMLParser):
    """Extract clean readable text and page title from HTML using Python stdlib."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "iframe", "template"})
    _BLOCK_TAGS = frozenset(
        {
            "p",
            "div",
            "section",
            "article",
            "main",
            "header",
            "footer",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "li",
            "tr",
            "br",
            "blockquote",
            "pre",
        }
    )

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self._title_parts: list[str] = []
        self._text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)
        elif self._skip_depth == 0:
            self._text_parts.append(data)

    def extract(self) -> tuple[str, str]:
        title = re.sub(r"\s+", " ", unescape("".join(self._title_parts))).strip()
        raw = unescape("".join(self._text_parts))
        lines = [re.sub(r"[ \t\r\f\v]+", " ", line).strip() for line in raw.splitlines()]
        cleaned = "\n".join(line for line in lines if line)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
        return title, cleaned


def extract_html_text(html: str) -> tuple[str, str]:
    parser = _HTMLTextExtractor()
    parser.feed(html)
    parser.close()
    return parser.extract()


def parse_ddg_html(html: str) -> list[dict[str, str]]:
    parser = _DuckDuckGoHTMLParser()
    parser.feed(html)
    parser.close()
    return parser.finalize()


def _format_search_results(query: str, results: list[dict[str, str]], source: str) -> str:
    if not results:
        return f"No web search results found for: {query}"

    lines = [f"Web search results for '{query}' (via {source}):"]
    for idx, item in enumerate(results, start=1):
        lines.append(f"\n{idx}. {item['title']}")
        lines.append(f"   URL: {item['url']}")
        if item.get("snippet"):
            lines.append(f"   {item['snippet']}")

    text = "\n".join(lines).strip()
    if len(text) > MAX_SEARCH_CHARS:
        text = text[: MAX_SEARCH_CHARS - 20].rstrip() + "\n...[truncated]"
    return text


async def _search_searxng(
    client: httpx.AsyncClient, base_url: str, query: str, max_results: int
) -> list[dict[str, str]]:
    url = base_url.rstrip("/") + "/search"
    resp = await client.get(url, params={"q": query, "format": "json"})
    resp.raise_for_status()
    data = resp.json()
    out: list[dict[str, str]] = []
    for item in data.get("results", [])[:max_results]:
        title = str(item.get("title") or "").strip()
        link = str(item.get("url") or "").strip()
        snippet = str(item.get("content") or "").strip()
        if title and link:
            out.append({"title": title, "url": link, "snippet": snippet})
    return out


async def _search_duckduckgo(
    client: httpx.AsyncClient, query: str, max_results: int
) -> list[dict[str, str]]:
    resp = await client.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query},
        headers={**DEFAULT_HEADERS, "Referer": "https://html.duckduckgo.com/"},
    )
    if resp.status_code != 200:
        return []
    return parse_ddg_html(resp.text)[:max_results]


async def _search_wikipedia(
    client: httpx.AsyncClient, query: str, max_results: int, lang: str = "en"
) -> list[dict[str, str]]:
    resp = await client.get(
        f"https://{lang}.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "list": "search",
            "format": "json",
            "utf8": "1",
            "srlimit": str(max_results),
            "srsearch": query,
        },
        headers={"User-Agent": "llmTalk/0.1 (local autonomous LLM observatory)"},
    )
    resp.raise_for_status()
    data = resp.json()
    hits = (data.get("query") or {}).get("search") or []
    out: list[dict[str, str]] = []
    for hit in hits[:max_results]:
        title = str(hit.get("title") or "").strip()
        raw_snippet = str(hit.get("snippet") or "")
        snippet = re.sub(r"<[^>]+>", "", unescape(raw_snippet)).strip()
        if title:
            slug = title.replace(" ", "_")
            out.append(
                {
                    "title": title,
                    "url": f"https://{lang}.wikipedia.org/wiki/{slug}",
                    "snippet": snippet,
                }
            )
    return out


async def search_web(
    query: str,
    max_results: int = 5,
    *,
    client: httpx.AsyncClient | None = None,
) -> str:
    """Search the public web without requiring API keys (SearXNG -> DuckDuckGo -> Wikipedia)."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return "Search error: query cannot be empty."

    limit = max(1, min(int(max_results or 5), 8))
    searxng_url = os.environ.get("LLMTALK_SEARXNG_URL", "").strip()

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=HTTP_TIMEOUT, follow_redirects=True)
    try:
        if searxng_url:
            try:
                results = await _search_searxng(http, searxng_url, cleaned_query, limit)
                if results:
                    return _format_search_results(cleaned_query, results, "SearXNG")
            except Exception:
                pass

        try:
            results = await _search_duckduckgo(http, cleaned_query, limit)
            if results:
                return _format_search_results(cleaned_query, results, "DuckDuckGo")
        except Exception:
            pass

        # Reliable fallback via Wikipedia Search API
        try:
            results = await _search_wikipedia(http, cleaned_query, limit, lang="en")
            if results:
                return _format_search_results(cleaned_query, results, "Wikipedia")
        except Exception as exc:
            return f"Web search failed: {exc}"

        return f"No web search results found for: {cleaned_query}"
    finally:
        if owns_client:
            await http.aclose()


async def fetch_webpage(
    url: str,
    *,
    client: httpx.AsyncClient | None = None,
    skip_dns_check: bool = False,
) -> str:
    """Fetch a public HTTP/HTTPS webpage safely and return clean readable text."""
    current_url = url.strip()
    if not current_url:
        return "Fetch error: URL cannot be empty."

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=HTTP_TIMEOUT, follow_redirects=False)
    try:
        for _ in range(MAX_REDIRECTS + 1):
            if not skip_dns_check:
                ok, reason = await validate_public_url(current_url)
                if not ok:
                    return f"Fetch blocked: {reason}"
            else:
                parsed = urlparse(current_url)
                if parsed.scheme not in ("http", "https") or not parsed.hostname:
                    return "Fetch blocked: Only http:// and https:// URLs are allowed."

            async with http.stream("GET", current_url, headers=DEFAULT_HEADERS) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("location")
                    if not location:
                        return f"Fetch error: HTTP {resp.status_code} redirect without Location header."
                    current_url = urljoin(current_url, location)
                    continue

                if resp.status_code >= 400:
                    return f"Fetch error: HTTP {resp.status_code} for {current_url}"

                content_type = (resp.headers.get("content-type") or "").lower()
                is_text_like = (
                    not content_type
                    or "text/" in content_type
                    or "application/json" in content_type
                    or "application/xml" in content_type
                    or "application/xhtml+xml" in content_type
                )
                if not is_text_like:
                    return f"Fetch skipped: unsupported content type '{content_type}'."

                chunks: list[bytes] = []
                total = 0
                truncated_download = False
                async for chunk in resp.aiter_bytes():
                    if total + len(chunk) > MAX_DOWNLOAD_BYTES:
                        chunks.append(chunk[: MAX_DOWNLOAD_BYTES - total])
                        truncated_download = True
                        break
                    chunks.append(chunk)
                    total += len(chunk)

                encoding = resp.encoding or "utf-8"
                body = b"".join(chunks).decode(encoding, errors="replace")

                if "html" in content_type or "<html" in body[:500].lower():
                    title, text = extract_html_text(body)
                else:
                    title, text = "", body.strip()

                header = f"URL: {current_url}\n"
                if title:
                    header += f"Title: {title}\n"
                combined = f"{header}\n{text}".strip()
                if len(combined) > MAX_PAGE_CHARS:
                    combined = combined[: MAX_PAGE_CHARS - 20].rstrip() + "\n...[truncated]"
                elif truncated_download:
                    combined += "\n...[download truncated]"
                return combined

        return f"Fetch error: too many redirects (>{MAX_REDIRECTS})."
    except Exception as exc:
        return f"Fetch error: {exc}"
    finally:
        if owns_client:
            await http.aclose()


async def execute_web_tool(name: str, arguments: dict[str, Any] | None) -> ToolAction:
    """Execute one read-only web access tool call and wrap the result as a ToolAction."""
    args = arguments if isinstance(arguments, dict) else {}

    if name == "web_search":
        query = str(args.get("query", "")).strip()
        raw_max = args.get("max_results", 5)
        try:
            max_results = int(raw_max)
        except (TypeError, ValueError):
            max_results = 5
        result = await search_web(query, max_results=max_results)
        return ToolAction(
            tool_name="web_search",
            arguments={"query": query, "max_results": max(1, min(max_results, 8))},
            result=result,
            private=True,
        )

    if name == "fetch_webpage":
        url = str(args.get("url", "")).strip()
        result = await fetch_webpage(url)
        return ToolAction(
            tool_name="fetch_webpage",
            arguments={"url": url},
            result=result,
            private=True,
        )

    return ToolAction(
        tool_name=name,
        arguments=args,
        result="unknown_web_tool",
        private=True,
    )
