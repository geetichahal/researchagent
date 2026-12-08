"""Tests for the research tools.

Offline tests use small hand-written API responses. Live tests (marked
`network`) call the real APIs and only run with:  pytest -m network
"""

import time

import pytest

from src import tools
from src.tools import ToolError, parse_arxiv, parse_wikipedia_page, parse_wikipedia_search

WIKI_SEARCH = {"query": {"search": [
    {"title": "Retrieval-augmented generation",
     "snippet": '<span class="searchmatch">Retrieval</span>-augmented generation (RAG) &amp; more'},
    {"title": "Vector database", "snippet": "A vector database stores embeddings"},
]}}

WIKI_PAGE = {"query": {"pages": [{"title": "Retrieval-augmented generation",
                                  "fullurl": "https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
                                  "extract": "RAG is a technique. " * 600}]}}

ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2005.11401v4</id>
    <published>2020-05-22T17:40:25Z</published>
    <title>Retrieval-Augmented Generation for
      Knowledge-Intensive NLP Tasks</title>
    <summary>  Large pre-trained language models have been shown to store factual
      knowledge &amp; more.  </summary>
    <author><name>Patrick Lewis</name></author>
    <author><name>Ethan Perez</name></author>
    <author><name>Aleksandra Piktus</name></author>
    <author><name>Fabio Petroni</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <published>2017-06-12T17:57:34Z</published>
    <title>Attention Is All You Need</title>
    <summary>The dominant sequence transduction models...</summary>
    <author><name>Ashish Vaswani</name></author>
  </entry>
</feed>"""


def test_wikipedia_search_strips_html():
    results = parse_wikipedia_search(WIKI_SEARCH)
    assert results[0] == {"title": "Retrieval-augmented generation",
                          "snippet": "Retrieval-augmented generation (RAG) & more"}
    assert len(results) == 2


def test_wikipedia_search_empty():
    assert parse_wikipedia_search({"query": {"search": []}}) == []


def test_wikipedia_page_is_truncated_at_a_word():
    page = parse_wikipedia_page(WIKI_PAGE, max_chars=100)
    assert page.kind == "wikipedia" and page.url.startswith("https://en.wikipedia.org/")
    assert len(page.text) <= 106 and page.text.endswith(" [...]")
    assert not page.text[:-6].endswith(("techn", "i"))  # didn't cut mid-word


def test_wikipedia_missing_page_gives_helpful_error():
    with pytest.raises(ToolError, match="wikipedia_search"):
        parse_wikipedia_page({"query": {"pages": [{"title": "Nope", "missing": True}]}})


def test_arxiv_parsing():
    papers = parse_arxiv(ARXIV_XML)
    assert [p.title for p in papers] == ["Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
                                         "Attention Is All You Need"]
    first = papers[0]
    assert first.kind == "arxiv"
    assert first.url == "https://arxiv.org/abs/2005.11401v4"
    assert first.meta == "Patrick Lewis, Ethan Perez, Aleksandra Piktus et al. (2020-05-22)"
    assert first.text == "Large pre-trained language models have been shown to store factual knowledge & more."
    assert papers[1].meta == "Ashish Vaswani (2017-06-12)"


def test_arxiv_empty_and_broken_responses():
    assert parse_arxiv('<feed xmlns="http://www.w3.org/2005/Atom"></feed>') == []
    with pytest.raises(ToolError):
        parse_arxiv("<html>Service unavailable")


# ---------------- Live API tests ----------------

@pytest.mark.network
def test_live_wikipedia():
    results = tools.wikipedia_search("Transformer deep learning architecture")
    assert results
    page = tools.wikipedia_page("Transformer (deep learning)")
    assert "attention" in page.text.lower() and page.url


@pytest.mark.network
def test_live_wikipedia_follows_redirects():
    assert tools.wikipedia_page("Large language models").title == "Large language model"  # plural redirects


@pytest.mark.network
def test_live_arxiv_and_rate_limit():
    start = time.monotonic()
    first = tools.arxiv_search("attention is all you need", limit=2)
    second = tools.arxiv_search("retrieval augmented generation", limit=2)
    assert first and second and all(p.url.startswith("https://arxiv.org/") for p in first + second)
    assert time.monotonic() - start >= tools.ARXIV_MIN_INTERVAL  # second call waited


def test_arxiv_query_requires_every_word():
    from src.tools import build_arxiv_query
    assert build_arxiv_query("retrieval augmented generation") == "all:retrieval AND all:augmented AND all:generation"
    assert build_arxiv_query("retrieval-augmented (RAG)!") == "all:retrieval AND all:augmented AND all:RAG"
    assert build_arxiv_query("attention is all you need") == "all:attention AND all:need"  # common words dropped
    assert build_arxiv_query("what is it") == "all:what AND all:is AND all:it"  # all common: keep them
    with pytest.raises(ToolError):
        build_arxiv_query("???")


class _FakeResp:
    def __init__(self, status, headers=None):
        self.status_code, self.headers = status, headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"{self.status_code}")


def test_rate_limited_requests_are_retried(monkeypatch):
    replies = [_FakeResp(429, {"Retry-After": "0"}), _FakeResp(429), _FakeResp(200)]
    monkeypatch.setattr(tools._session, "get", lambda *a, **k: replies.pop(0))
    monkeypatch.setattr(tools.time, "sleep", lambda s: None)
    assert tools._get("https://api.test/x", {}).status_code == 200 and not replies


def test_gives_up_after_repeated_rate_limits(monkeypatch):
    monkeypatch.setattr(tools._session, "get", lambda *a, **k: _FakeResp(429))
    monkeypatch.setattr(tools.time, "sleep", lambda s: None)
    with pytest.raises(ToolError):
        tools._get("https://api.test/y", {})


def test_requests_to_same_api_are_spaced_out(monkeypatch):
    slept = []
    monkeypatch.setattr(tools._session, "get", lambda *a, **k: _FakeResp(200))
    monkeypatch.setattr(tools.time, "sleep", slept.append)
    tools._get("https://api.test/z", {}, min_interval=1.0)
    tools._get("https://api.test/z", {}, min_interval=1.0)
    assert slept and slept[-1] > 0.9  # second call waited
