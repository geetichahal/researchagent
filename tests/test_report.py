"""Tests for citation checking and report formatting (no API calls)."""

from src.report import Finding, Report, check_report, citation_order, to_markdown
from src.tools import Source

SOURCES = {
    "S1": Source("wikipedia", "Transformer (deep learning)", "https://en.wikipedia.org/wiki/Transformer_(deep_learning)",
                 "The transformer architecture was proposed in the 2017 paper Attention Is All You Need "
                 "by researchers at Google. It relies on multi-head attention instead of recurrence."),
    "S2": Source("arxiv", "Attention Is All You Need", "https://arxiv.org/abs/1706.03762",
                 "The Transformer achieves 28.4 BLEU on the WMT 2014 English-to-German translation task.",
                 meta="Ashish Vaswani et al. (2017-06-12)"),
    "S3": Source("wikipedia", "Unused article", "https://en.wikipedia.org/wiki/Unused", "Never cited."),
}


def report(*findings):
    return Report("q", "Title", "Summary.", list(findings), ["What next?"], "Only two sources.")


def test_valid_citations_kept_and_normalised():
    f = Finding("The transformer was proposed in 2017 by Google researchers.", ["S1", "[s2]", "S1", "1"])
    check_report(report(f), SOURCES)
    assert f.citations == ["S1", "S2"] and not f.invalid_citations and not f.flags


def test_made_up_citation_is_removed_and_flagged():
    f = Finding("The transformer relies on multi-head attention.", ["S1", "S9"])
    check_report(report(f), SOURCES)
    assert f.citations == ["S1"] and f.invalid_citations == ["S9"]
    assert any("invalid citation" in flag for flag in f.flags)


def test_finding_with_only_invalid_citations_is_unsupported():
    f = Finding("Transformers were invented in 1990.", ["S7"])
    check_report(report(f), SOURCES)
    assert f.citations == [] and "no valid citation" in f.flags


def test_number_not_in_cited_source_is_flagged():
    f = Finding("The Transformer achieves 31.2 BLEU on WMT 2014 English-to-German.", ["S2"])
    check_report(report(f), SOURCES)
    assert f.missing_numbers == ["31.2"]


def test_number_must_be_in_the_CITED_source():
    """28.4 is in S2, but this claim only cites S1, so it's still flagged."""
    f = Finding("The Transformer achieves 28.4 BLEU.", ["S1"])
    check_report(report(f), SOURCES)
    assert f.missing_numbers == ["28.4"]


def test_correct_numbers_pass_including_dates_and_commas():
    f = Finding("The 2017 Transformer achieves 28.4 BLEU on WMT 2014.", ["S2"])
    check_report(report(f), SOURCES)
    assert f.missing_numbers == []


def test_weak_word_overlap_is_flagged():
    f = Finding("Quantum computers will replace classical banking infrastructure soon.", ["S1"])
    check_report(report(f), SOURCES)
    assert f.overlap < 0.5 and any("weak support" in flag for flag in f.flags)


def test_markdown_renumbers_in_order_of_first_use():
    r = report(Finding("It achieves 28.4 BLEU on WMT 2014.", ["S2"]),
               Finding("It was proposed by Google researchers in 2017.", ["S1", "S2"]))
    check_report(r, SOURCES)
    assert citation_order(r) == ["S2", "S1"]
    md = to_markdown(r, SOURCES)
    assert "achieves 28.4 BLEU on WMT 2014. [1]" in md
    assert "Google researchers in 2017. [2][1]" in md
    assert "1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762), Ashish Vaswani et al. (2017-06-12)" in md
    assert "Unused article" not in md  # sources never cited aren't listed


def test_markdown_shows_warnings():
    r = report(Finding("It achieves 99.9 BLEU.", ["S2"]))
    check_report(r, SOURCES)
    assert "⚠️" in to_markdown(r, SOURCES) and len(r.flagged) == 1
