"""Step 6: Evaluate the research agent.

For each question in eval/questions.json:
  research -> report -> heuristic checks -> LLM judge
and measure:
  - fact recall:      share of required facts that appear in the report
  - faithfulness:     judge verdicts per finding (supported / partial / unsupported)
  - heuristic recall: of findings the judge did NOT fully support, how many the
                      fast heuristic checks flagged
  - behaviour:        steps, sources, whether it opened any article/page,
                      whether arXiv was used when the question asked about research

Run from the project root:  python -m eval.run_eval
Results are cached per question (eval/.cache.json), so an interrupted run resumes.
"""

import json
import time
from pathlib import Path

from eval.judge import judge_report
from src.agent import run_agent
from src.report import write_report

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "eval" / "questions.json"
CACHE = ROOT / "eval" / ".cache.json"
RESULTS_JSON = ROOT / "eval" / "results.json"
RESULTS_MD = ROOT / "eval" / "results.md"
PAUSE_SECONDS = 5


def evaluate_one(item: dict) -> dict:
    start = time.monotonic()
    agent = run_agent(item["q"])
    report = write_report(item["q"], agent.sources)
    verdicts = judge_report(report, agent.sources)

    text = " ".join([report.title, report.summary] + [f.text for f in report.findings]).lower()
    found = [f for f in item["facts"] if f.lower() in text]
    tools = [s.tool for s in agent.steps]
    findings = [{"text": f.text, "citations": f.citations, "flags": f.flags,
                 "verdict": v["verdict"], "reason": v["reason"]} for f, v in zip(report.findings, verdicts)]
    return {
        "id": item["id"], "q": item["q"], "seconds": round(time.monotonic() - start, 1),
        "facts_required": item["facts"], "facts_found": found,
        "steps": len(agent.steps), "tools": tools, "stopped": agent.stopped_reason,
        "sources": len(agent.sources),
        "opened_page": any(t in ("wikipedia_page", "read_webpage") for t in tools),
        "used_arxiv": "arxiv_search" in tools, "needs_arxiv": item.get("needs_arxiv", False),
        "findings": findings,
    }


def pct(part, whole) -> float:
    return round(100 * part / whole, 1) if whole else 0.0


def summarise(rows: list[dict]) -> dict:
    findings = [f for r in rows for f in r["findings"]]
    verdict_counts = {v: sum(f["verdict"] == v for f in findings) for v in ("supported", "partial", "unsupported")}
    not_supported = [f for f in findings if f["verdict"] != "supported"]
    supported = [f for f in findings if f["verdict"] == "supported"]
    arxiv_qs = [r for r in rows if r["needs_arxiv"]]
    return {
        "questions": len(rows),
        "fact_recall": pct(sum(len(r["facts_found"]) for r in rows), sum(len(r["facts_required"]) for r in rows)),
        "questions_all_facts": sum(len(r["facts_found"]) == len(r["facts_required"]) for r in rows),
        "findings": len(findings),
        "supported": pct(verdict_counts["supported"], len(findings)),
        "partial": pct(verdict_counts["partial"], len(findings)),
        "unsupported": pct(verdict_counts["unsupported"], len(findings)),
        "heuristic_flagged_not_supported": sum(bool(f["flags"]) for f in not_supported),
        "not_supported": len(not_supported),
        "heuristic_false_alarms": sum(bool(f["flags"]) for f in supported),
        "avg_steps": round(sum(r["steps"] for r in rows) / len(rows), 1),
        "avg_sources": round(sum(r["sources"] for r in rows) / len(rows), 1),
        "avg_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 1),
        "opened_page": sum(r["opened_page"] for r in rows),
        "arxiv_when_needed": f"{sum(r['used_arxiv'] for r in arxiv_qs)}/{len(arxiv_qs)}",
        "step_limit_hits": sum(r["stopped"] == "step_limit" for r in rows),
    }


def write_markdown(s: dict, rows: list[dict]) -> None:
    lines = [
        "# Evaluation results", "",
        f"{s['questions']} research questions · {s['findings']} findings judged · average {s['avg_seconds']}s per question", "",
        "## Accuracy and faithfulness", "",
        "| Metric | Result |", "|---|---|",
        f"| Required facts found in the report | **{s['fact_recall']}%** ({s['questions_all_facts']}/{s['questions']} questions had every fact) |",
        f"| Findings fully supported by their cited sources (judge) | **{s['supported']}%** |",
        f"| Partially supported | {s['partial']}% |",
        f"| Not supported | {s['unsupported']}% |",
        f"| Not-fully-supported findings also flagged by the heuristic checks | {s['heuristic_flagged_not_supported']}/{s['not_supported']} |",
        f"| Supported findings wrongly flagged by the heuristics | {s['heuristic_false_alarms']} |", "",
        "## Agent behaviour", "",
        "| Metric | Result |", "|---|---|",
        f"| Average steps / sources | {s['avg_steps']} / {s['avg_sources']} |",
        f"| Questions where it opened at least one article or page | {s['opened_page']}/{s['questions']} |",
        f"| Used arXiv when the question asked about research | {s['arxiv_when_needed']} |",
        f"| Hit the step limit | {s['step_limit_hits']} |", "",
        "## Per question", "",
        "| # | Question | Facts | Supported | Steps | Opened a page |", "|---|---|---|---|---|---|",
    ]
    for r in rows:
        sup = sum(f["verdict"] == "supported" for f in r["findings"])
        lines.append(f"| {r['id']} | {r['q']} | {len(r['facts_found'])}/{len(r['facts_required'])} | "
                     f"{sup}/{len(r['findings'])} | {r['steps']} | {'yes' if r['opened_page'] else 'no'} |")
    lines += ["", "## Findings the judge did not fully support", ""]
    for r in rows:
        for f in r["findings"]:
            if f["verdict"] != "supported":
                flag = f" · heuristic flags: {'; '.join(f['flags'])}" if f["flags"] else " · not flagged by heuristics"
                lines.append(f"- **Q{r['id']}** ({f['verdict']}): {f['text']}  \n  _Judge: {f['reason']}{flag}_")
    RESULTS_MD.write_text("\n".join(lines) + "\n")


def main() -> None:
    questions = json.loads(QUESTIONS.read_text())["questions"]
    done = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    rows = []
    for item in questions:
        key = str(item["id"])
        if key in done:
            rows.append(done[key])
            print(f"[{item['id']:2}] (saved) {item['q'][:60]}")
            continue
        row = evaluate_one(item)
        done[key] = row
        CACHE.write_text(json.dumps(done, indent=2, ensure_ascii=False))
        rows.append(row)
        sup = sum(f["verdict"] == "supported" for f in row["findings"])
        print(f"[{item['id']:2}] facts {len(row['facts_found'])}/{len(row['facts_required'])} · "
              f"supported {sup}/{len(row['findings'])} · {row['steps']} steps · "
              f"page {'yes' if row['opened_page'] else 'no'} · {row['seconds']}s  {item['q'][:45]}")
        time.sleep(PAUSE_SECONDS)

    summary = summarise(rows)
    RESULTS_JSON.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False))
    write_markdown(summary, rows)
    print(f"\nFacts {summary['fact_recall']}% · supported {summary['supported']}% · partial {summary['partial']}% · "
          f"unsupported {summary['unsupported']}% · opened a page {summary['opened_page']}/{summary['questions']}")


if __name__ == "__main__":
    main()
