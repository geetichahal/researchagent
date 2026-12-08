"""Offline tests for the evaluation helpers (no API calls)."""

from eval.judge import build_judge_prompt, parse_verdicts
from eval.run_eval import summarise
from src.report import Finding, Report
from src.tools import Source

SOURCES = {"S1": Source("wikipedia", "Turing test", "https://en.wikipedia.org/wiki/Turing_test",
                        "The test was introduced by Turing in his 1950 paper.")}


def test_judge_prompt_includes_each_claim_and_only_its_cited_sources():
    r = Report("q", "t", "s", [Finding("Proposed in 1950.", ["S1"]), Finding("Uncited claim.", [])], [], "")
    prompt = build_judge_prompt(r, SOURCES)
    assert "CLAIM 1: Proposed in 1950." in prompt and "1950 paper" in prompt
    assert "CLAIM 2: Uncited claim.\nSOURCES CITED FOR CLAIM 2:\n(no valid sources cited)" in prompt
    assert "<untrusted_content" in prompt


def test_missing_or_invalid_verdicts_count_as_unsupported():
    data = {"verdicts": [{"claim": 1, "verdict": "supported", "reason": "ok"},
                         {"claim": 2, "verdict": "maybe", "reason": "bad label"}]}
    verdicts = parse_verdicts(data, 3)
    assert [v["verdict"] for v in verdicts] == ["supported", "unsupported", "unsupported"]


def test_summary_metrics():
    rows = [
        {"facts_required": ["a", "b"], "facts_found": ["a", "b"], "steps": 3, "sources": 2, "seconds": 10,
         "opened_page": True, "used_arxiv": False, "needs_arxiv": False, "stopped": "answered",
         "findings": [{"verdict": "supported", "flags": []}, {"verdict": "partial", "flags": ["weak support"]}]},
        {"facts_required": ["c"], "facts_found": [], "steps": 5, "sources": 4, "seconds": 20,
         "opened_page": False, "used_arxiv": True, "needs_arxiv": True, "stopped": "step_limit",
         "findings": [{"verdict": "unsupported", "flags": []}, {"verdict": "supported", "flags": ["x"]}]},
    ]
    s = summarise(rows)
    assert s["fact_recall"] == 66.7 and s["questions_all_facts"] == 1
    assert (s["supported"], s["partial"], s["unsupported"]) == (50.0, 25.0, 25.0)
    assert s["heuristic_flagged_not_supported"] == 1 and s["not_supported"] == 2
    assert s["heuristic_false_alarms"] == 1
    assert s["opened_page"] == 1 and s["arxiv_when_needed"] == "1/1" and s["step_limit_hits"] == 1


def test_judge_sees_paper_authors_and_date():
    """Regression: authors/date live in `meta`; without them the judge wrongly rejected correct claims."""
    paper = {"S1": Source("arxiv", "Attention Is All You Need", "https://arxiv.org/abs/1706.03762",
                          "The dominant sequence transduction models...", meta="Ashish Vaswani et al. (2017-06-12)")}
    r = Report("q", "t", "s", [Finding("It was written by Ashish Vaswani et al. in June 2017.", ["S1"])], [], "")
    assert "Ashish Vaswani et al. (2017-06-12)" in build_judge_prompt(r, paper)
