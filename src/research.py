"""The full pipeline: agent researches -> report is written -> citations are checked.

    python -m src.research "your question"
"""

from collections.abc import Callable
from dataclasses import dataclass

from src.agent import AgentResult, Step, run_agent
from src.report import Report, to_markdown, write_report


@dataclass
class ResearchResult:
    agent: AgentResult
    report: Report
    markdown: str


def research(question: str, on_step: Callable[[Step], None] | None = None) -> ResearchResult:
    question = question.strip()
    if not question:
        raise ValueError("Question is empty")
    agent_result = run_agent(question, on_step=on_step)
    report = write_report(question, agent_result.sources)
    return ResearchResult(agent_result, report, to_markdown(report, agent_result.sources))


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What is retrieval-augmented generation and why is it useful?"
    print(f"Researching: {q}\n")
    r = research(q, on_step=lambda s: print(f"  → {s.tool}({', '.join(map(repr, s.args.values()))})  {s.summary}"))
    n, flagged = len(r.report.findings), len(r.report.flagged)
    print(f"\n{len(r.agent.steps)} steps · {len(r.agent.sources)} sources retrieved · "
          f"{n} findings, {flagged} flagged by citation checks\n")
    print(r.markdown)
