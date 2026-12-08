"""Step 1: The tools the research agent can use.

  wikipedia_search(query)  -> find relevant article titles
  wikipedia_page(title)    -> read an article's text
  arxiv_search(query)      -> find research papers (title, authors, date, abstract)

All tools use free public APIs (no key). Every result is a `Source` with a
title, URL and text, so the final report can cite exactly where each claim
came from.

Parsing is kept separate from downloading, so the parsers can be tested
offline with small sample responses (see tests/test_tools.py).
"""

import html
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import requests

# A generic, descriptive User-Agent, as Wikipedia's API policy asks for.
USER_AGENT = "research-assistant-demo/0.1 (educational project; python-requests)"
TIMEOUT = 20
MAX_PAGE_CHARS = 6000   # keep each article short enough for the model's context
WIKI_API = "https://en.wikipedia.org/w/api.php"
ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_MIN_INTERVAL = 3.0  # arXiv asks for at most one request every 3 seconds

_session = requests.Session()
_session.headers["User-Agent"] = USER_AGENT


class ToolError(RuntimeError):
    """A tool failed (network error, bad response). Shown to the agent as a message."""


@dataclass
class Source:
    kind: str     # "wikipedia", "arxiv" or "web"
    title: str
    url: str
    text: str     # article text or paper abstract
    meta: str = ""  # e.g. authors and date for papers
    warnings: list[str] = field(default_factory=list)  # e.g. suspected prompt injection


WIKI_MIN_INTERVAL = 0.5   # be polite to Wikipedia: at most ~2 requests per second
RATE_LIMIT_RETRIES = 3
_last_call: dict[str, float] = {}


def _get(url: str, params: dict, min_interval: float = WIKI_MIN_INTERVAL) -> requests.Response:
    """GET with a minimum gap between calls to the same API, and retries when rate-limited (HTTP 429)."""
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        wait = min_interval - (time.monotonic() - _last_call.get(url, 0.0))
        if wait > 0:
            time.sleep(wait)
        _last_call[url] = time.monotonic()
        try:
            response = _session.get(url, params=params, timeout=TIMEOUT)
        except requests.RequestException as e:
            raise ToolError(f"Request to {url} failed: {e}") from e
        if response.status_code == 429 and attempt < RATE_LIMIT_RETRIES:
            retry_after = response.headers.get("Retry-After", "")
            time.sleep(min(int(retry_after), 30) if retry_after.isdigit() else 2 * (attempt + 1))
            continue
        try:
            response.raise_for_status()
        except requests.RequestException as e:
            raise ToolError(f"Request to {url} failed: {e}") from e
        return response
    raise ToolError(f"Request to {url} failed: rate limited")  # not reached


def _clean(text: str) -> str:
    """Remove HTML tags/entities and squash whitespace."""
    text = re.sub(r"<[^>]+>", "", text or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


# ---------------- Wikipedia ----------------

def parse_wikipedia_search(data: dict) -> list[dict]:
    return [{"title": r["title"], "snippet": _clean(r.get("snippet", ""))}
            for r in data.get("query", {}).get("search", [])]


def wikipedia_search(query: str, limit: int = 5) -> list[dict]:
    """Search Wikipedia. Returns [{title, snippet}] for the agent to choose from."""
    data = _get(WIKI_API, {"action": "query", "list": "search", "srsearch": query,
                           "srlimit": limit, "format": "json"}).json()
    return parse_wikipedia_search(data)


def parse_wikipedia_page(data: dict, max_chars: int = MAX_PAGE_CHARS) -> Source:
    pages = data.get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        raise ToolError("No Wikipedia article with that title. Use wikipedia_search to find the exact title.")
    page = pages[0]
    text = (page.get("extract") or "").strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + " [...]"
    return Source("wikipedia", page["title"], page.get("fullurl", ""), text)


def wikipedia_page(title: str) -> Source:
    """Read the plain text of a Wikipedia article (first ~6,000 characters)."""
    data = _get(WIKI_API, {"action": "query", "prop": "extracts|info", "inprop": "url", "explaintext": 1,
                           "redirects": 1, "titles": title, "format": "json", "formatversion": 2}).json()
    return parse_wikipedia_page(data)


# ---------------- arXiv ----------------

_ATOM = {"a": "http://www.w3.org/2005/Atom"}


def parse_arxiv(xml_text: str) -> list[Source]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        raise ToolError(f"arXiv returned an unreadable response: {e}") from e
    papers = []
    for entry in root.findall("a:entry", _ATOM):
        title = _clean(entry.findtext("a:title", "", _ATOM))
        if not title:
            continue
        authors = [_clean(a.findtext("a:name", "", _ATOM)) for a in entry.findall("a:author", _ATOM)]
        author_text = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
        published = (entry.findtext("a:published", "", _ATOM) or "")[:10]
        url = entry.findtext("a:id", "", _ATOM).strip().replace("http://", "https://")
        papers.append(Source("arxiv", title, url, _clean(entry.findtext("a:summary", "", _ATOM)),
                             meta=f"{author_text} ({published})"))
    return papers


ARXIV_STOPWORDS = set("""a an the and or of in on for to with by from at as is are was were be been it its this
that these those what which who how why when where do does did can could should would will you your we our
all any some not no into about using use""".split())


def build_arxiv_query(query: str) -> str:
    """Require EVERY word: 'all:a all:b' would match papers with ANY of the words.

    "retrieval augmented generation" -> "all:retrieval AND all:augmented AND all:generation"
    """
    words = re.findall(r"[A-Za-z0-9]+", query)
    if not words:
        raise ToolError("The arXiv search needs at least one word.")
    # Common words like "is" or "you" aren't indexed, so requiring them matches nothing.
    keep = [w for w in words if w.lower() not in ARXIV_STOPWORDS] or words
    return " AND ".join(f"all:{w}" for w in keep[:8])


def arxiv_search(query: str, limit: int = 5) -> list[Source]:
    """Search arXiv for research papers. Returns titles, authors, dates and abstracts."""
    response = _get(ARXIV_API, {"search_query": build_arxiv_query(query), "max_results": limit,
                                "sortBy": "relevance"}, min_interval=ARXIV_MIN_INTERVAL)
    return parse_arxiv(response.text)


if __name__ == "__main__":
    # Quick manual test:  python -m src.tools "your topic"
    import sys

    topic = " ".join(sys.argv[1:]) or "retrieval augmented generation"
    print("== wikipedia_search")
    results = wikipedia_search(topic)
    for r in results:
        print(f"  {r['title']}: {r['snippet'][:90]}")
    if results:
        page = wikipedia_page(results[0]["title"])
        print(f"\n== wikipedia_page('{page.title}')  {page.url}\n  {len(page.text)} chars: {page.text[:200]}...")
    print("\n== arxiv_search")
    for p in arxiv_search(topic, limit=3):
        print(f"  {p.title}\n    {p.meta}  {p.url}")
