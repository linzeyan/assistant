"""Web tools: search the web and read a page as text.

Dependency-free beyond httpx (already the model/omlx transport): ``web_search`` scrapes
DuckDuckGo's HTML endpoint (no API key), ``fetch_url`` strips a page to readable text.
Both are read-only, but they DO make outbound network calls, hence short timeouts and
best-effort failure (a clear message, never a hang) so a flaky network degrades gracefully
instead of stalling the agent loop.

``fetch_url`` asks before it opens an address the model made up (see ``SeenAddresses``). An
address a page names opens without asking, so ``fetch_url`` only reaches public ones: a page
that talks the model into fetching http://127.0.0.1:9981/..., a router's admin page or a cloud
metadata endpoint would otherwise get the answer read back into the conversation.
"""

from __future__ import annotations

import asyncio
import ipaddress
from html.parser import HTMLParser
from urllib.parse import parse_qs, urljoin, urlparse

import httpx

from assistant.agent.tokens import cut_at_tokens

from .base import ToolContext, ToolResult
from .registry import registry

# A desktop UA — DuckDuckGo's HTML endpoint serves a usable result page to it; an empty
# UA tends to get the JS-only page with no parseable results.
_UA = "Mozilla/5.0 (Macintosh; Apple Silicon) Assistant/0.1"
# fetch_url needs the OPPOSITE of _UA: Wikimedia 403s browser-claiming UAs whose TLS
# fingerprint isn't a real browser (robot policy https://w.wiki/4wJS), but accepts a
# descriptive UA with a contact URL. DDG conversely rejects this one (202 challenge),
# hence two constants.
_FETCH_UA = "Assistant/0.1 (+https://gitlab.com/linzeyan/assistant) python-httpx"
_TIMEOUT = 12.0
_MAX_FETCH_BYTES = 5_000_000
_MAX_FETCH_CHARS = 6000  # cap fetched text so a long page can't blow the token budget
_MAX_PAGE_LINKS = 2000


class _NotPublic(Exception):
    pass


async def _require_public(request: httpx.Request) -> None:
    """httpx request hook, so it runs again for every redirect hop — a public URL that
    redirects to a private one is refused at the hop. The address is resolved here and again
    by the connection; a DNS answer that changes in between is not caught."""
    host = request.url.host
    try:
        addrs = [ipaddress.ip_address(host)]
    except ValueError:
        try:
            infos = await asyncio.get_running_loop().getaddrinfo(host, None)
        except OSError as exc:
            raise _NotPublic(f"cannot resolve {host}: {exc}") from exc
        addrs = [ipaddress.ip_address(info[4][0].split("%", 1)[0]) for info in infos]
    for addr in addrs:
        mapped = getattr(addr, "ipv4_mapped", None)
        addr = mapped or addr
        if not addr.is_global or addr.is_multicast:
            raise _NotPublic(f"{host} is a private or local address ({addr})")


def _clean_ddg(href: str | None) -> str:
    """DuckDuckGo wraps each result URL in a `/l/?uddg=<real-url>` redirect — unwrap it."""
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg")
        if target:
            return target[0]
    return href


class _DDGParser(HTMLParser):
    """Pull (title, url, snippet) triples out of the DuckDuckGo HTML results page."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict] = []
        self._cur: str | None = None  # "title" | "snippet" while inside that anchor
        self._href: str | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        cls = dict(attrs).get("class") or ""
        if "result__a" in cls:
            self._cur, self._href, self._buf = "title", dict(attrs).get("href"), []
        elif "result__snippet" in cls:
            self._cur, self._buf = "snippet", []

    def handle_data(self, data: str) -> None:
        if self._cur:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or not self._cur:
            return
        text = "".join(self._buf).strip()
        if self._cur == "title":
            self.results.append({"title": text, "url": _clean_ddg(self._href), "snippet": ""})
        elif self._cur == "snippet" and self.results:
            self.results[-1]["snippet"] = text
        self._cur, self._buf = None, []


class _TextExtractor(HTMLParser):
    """Reduce an HTML page to its visible text, dropping script/style/markup. ``links`` keeps
    the addresses its anchors point to."""

    _SKIP = {"script", "style", "noscript", "head", "svg", "template"}

    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self.parts: list[str] = []
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip += 1
        elif tag == "a" and (href := dict(attrs).get("href")):
            self.links.append(href)

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip:
            t = data.strip()
            if t:
                self.parts.append(t)


def _page_text(raw: bytes, encoding: str, html: bool, url: str) -> tuple[str, set[str]]:
    """The page's text and the addresses it links to."""
    body = raw.decode(encoding, "replace")
    if not html:
        return body.strip(), set()
    extractor = _TextExtractor()
    extractor.feed(body)
    links = set()
    for href in extractor.links[:_MAX_PAGE_LINKS]:
        try:
            links.add(urljoin(url, href.strip()))
        except ValueError:
            pass  # a malformed address on the page
    return "\n".join(extractor.parts).strip(), links


def _made_up(args: dict, ctx: ToolContext) -> bool:
    url = args.get("url")
    if not isinstance(url, str) or not url.strip().startswith(("http://", "https://")):
        return False  # refused by the handler
    return ctx.addresses is None or url.strip() not in ctx.addresses


@registry.tool(
    name="web_search",
    description=(
        "Search the web (DuckDuckGo) and return the top results as title + URL + "
        "snippet. Use this to look up current or external information you don't know "
        "(news, weather, prices, docs), then call fetch_url to read a result in full."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "search query"},
            "max_results": {"type": "integer", "description": "1-10, default 5"},
        },
        "required": ["query"],
    },
)
async def web_search(args: dict, ctx: ToolContext) -> ToolResult:
    query = (args.get("query") or "").strip()
    if not query:
        return ToolResult(False, "empty query")
    n = max(1, min(int(args.get("max_results") or 5), 10))
    try:
        async with httpx.AsyncClient(
            timeout=_TIMEOUT, follow_redirects=True, headers={"User-Agent": _UA}
        ) as client:
            resp = await client.post("https://html.duckduckgo.com/html/", data={"q": query})
            resp.raise_for_status()
            html = resp.text
    except Exception as exc:  # network/HTTP — best-effort, surface a clean message
        return ToolResult(False, f"web search failed: {exc}")
    parser = _DDGParser()
    parser.feed(html)
    results = [r for r in parser.results if r["url"]][:n]
    if not results:
        return ToolResult(False, "no results (DuckDuckGo may have rate-limited — retry)")
    if ctx.addresses is not None:
        ctx.addresses.add(r["url"] for r in results)
    lines = [
        f"{i}. {r['title']}\n   {r['url']}\n   {r['snippet']}".rstrip()
        for i, r in enumerate(results, 1)
    ]
    return ToolResult(True, "\n".join(lines))


@registry.tool(
    name="fetch_url",
    description=(
        "Fetch a web page (or a text/JSON URL) and return its readable text content, "
        "truncated. Use after web_search to read a result in detail. An address that came "
        "from neither the user, a search nor a fetched page needs the user's approval."
    ),
    parameters={
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "http(s) URL"},
            "max_chars": {
                "type": "integer",
                "description": f"cap on returned characters (default {_MAX_FETCH_CHARS})",
            },
        },
        "required": ["url"],
    },
    approval_when=_made_up,
)
async def fetch_url(args: dict, ctx: ToolContext) -> ToolResult:
    url = (args.get("url") or "").strip()
    if not url.startswith(("http://", "https://")):
        return ToolResult(False, "url must start with http:// or https://")
    cap = max(500, min(int(args.get("max_chars") or _MAX_FETCH_CHARS), 20_000))
    try:
        async with httpx.AsyncClient(
            timeout=_TIMEOUT, follow_redirects=True, headers={"User-Agent": _FETCH_UA},
            event_hooks={"request": [_require_public]},
        ) as client:
            async with client.stream("GET", url) as resp:
                resp.raise_for_status()
                raw = bytearray()
                async for chunk in resp.aiter_bytes():
                    raw += chunk
                    if len(raw) > _MAX_FETCH_BYTES:
                        break
    except _NotPublic as exc:
        return ToolResult(False, f"fetch not allowed: {exc}")
    except Exception as exc:
        return ToolResult(False, f"fetch failed: {exc}")
    cut_off = len(raw) > _MAX_FETCH_BYTES
    html = "html" in resp.headers.get("content-type", "").lower()
    text, links = await asyncio.to_thread(
        _page_text, bytes(raw[:_MAX_FETCH_BYTES]), resp.encoding or "utf-8", html, str(resp.url)
    )
    if links and ctx.addresses is not None:
        ctx.addresses.add(links)
    # The cap is expressed in characters, but the resource it protects is context TOKENS: a
    # CJK page tokenizes at ~1 token/char, so a plain [:cap] slice admitted ~4x the intended
    # context — one such page grew a turn by ~20k tokens and ground the whole machine into
    # swap (N94). Spend the same budget token-weighted instead: identical for English,
    # proportionally shorter for dense scripts.
    kept = cut_at_tokens(text, cap // 4)
    if len(kept) < len(text) or cut_off:
        total = f"over {len(text)}" if cut_off else len(text)
        kept += f"\n...[truncated, {total} chars total]"
    return ToolResult(True, kept or "(empty page)")
