"""Streamlit web app for the AI Research Assistant.

Run with:  streamlit run app.py
"""

import html
import os
import re
from pathlib import Path

import streamlit as st

from src.agent import MAX_STEPS, run_agent
from src.report import citation_order, to_markdown, write_report

st.set_page_config(page_title="ResearchAgent · Cited research in minutes", page_icon="🔬", layout="wide")

MAX_RESEARCH_PER_SESSION = 8   # each research uses ~5-12 API calls on a shared free-tier key
GITHUB_URL = "https://github.com/geetichahal/research-assistant"
TOOL_ICONS = {"wikipedia_search": "🔎", "wikipedia_page": "📖", "arxiv_search": "📄", "read_webpage": "🌐"}
TOOL_LABELS = {"wikipedia_search": "Searching Wikipedia", "wikipedia_page": "Reading article",
               "arxiv_search": "Searching arXiv papers", "read_webpage": "Reading web page"}
KIND_BADGES = {"wikipedia": "Wikipedia", "arxiv": "arXiv paper", "web": "Web page"}

EXAMPLES = [
    ("🧠", "What is retrieval-augmented generation and why is it useful?"),
    ("👁️", "How do vision transformers compare with convolutional neural networks?"),
    ("🤖", "What are AI agents and what are their main risks?"),
    ("🧬", "How has AlphaFold changed protein structure prediction?"),
    ("⚡", "What are the main techniques for making large language models smaller and faster?"),
    ("🌍", "What are the environmental costs of training large AI models?"),
]


# ---------------- API key (Streamlit Cloud secrets or local .env) ----------------
def key_from_secrets() -> str | None:
    try:
        secrets = dict(st.secrets)
    except Exception:
        return None
    for name in ("GEMINI_API_KEY", "gemini_api_key", "GOOGLE_API_KEY"):
        if secrets.get(name):
            return str(secrets[name]).strip()
    for section in secrets.values():
        if hasattr(section, "get"):
            for name in ("GEMINI_API_KEY", "api_key", "gemini_api_key"):
                if section.get(name):
                    return str(section[name]).strip()
    return None


if not os.environ.get("GEMINI_API_KEY") and (key := key_from_secrets()):
    os.environ["GEMINI_API_KEY"] = key
if not os.environ.get("GEMINI_API_KEY") and not Path(__file__).with_name(".env").exists():
    st.error('**Gemini API key not found.** On Streamlit Cloud: ⋮ → **Settings** → **Secrets**, add '
             '`GEMINI_API_KEY = "your-key"`, **Save**, then **Reboot app**.')

# ---------------- Styling ----------------
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
.hero {padding: 1.6rem 1.8rem; border-radius: 18px; margin-bottom: 1.2rem; color: white;
  background: linear-gradient(135deg, #7C2D12 0%, #C2410C 50%, #D97706 100%);}
.hero h1 {color: white; font-size: 2.1rem; margin: 0 0 .3rem 0; padding: 0;}
.hero p {color: rgba(255,255,255,.93); margin: 0 0 .9rem 0; font-size: 1.02rem;}
.badge {display: inline-block; padding: .22rem .7rem; margin: 0 .35rem .3rem 0; border-radius: 999px;
  background: rgba(255,255,255,.17); border: 1px solid rgba(255,255,255,.35); font-size: .8rem;}
.src {border: 1px solid #E5E7EB; border-left: 4px solid #C2410C; border-radius: 10px; padding: .75rem .95rem;
  margin-bottom: .65rem; background: #FFFCF9;}
.src.uncited {border-left-color: #D1D5DB; background: #FAFAFA;}
.src-head {display: flex; justify-content: space-between; gap: .6rem; align-items: baseline;}
.src-num {font-weight: 700; color: #C2410C; min-width: 2.2rem;}
.src-title {font-weight: 600; flex: 1;}
.src-title a {color: #1F2937; text-decoration: none;}
.src-title a:hover {text-decoration: underline;}
.kind {font-size: .72rem; padding: .1rem .5rem; border-radius: 999px; background: #F3F4F6; color: #374151; white-space: nowrap;}
.src-meta {color: #6B7280; font-size: .82rem; margin-top: .2rem;}
.src-warn {color: #92400E; background: #FEF3C7; border-radius: 6px; padding: .3rem .55rem; font-size: .82rem; margin-top: .45rem;}
.step {font-size: .92rem; padding: .15rem 0;}
.footer {text-align: center; color: #9CA3AF; font-size: .82rem; margin-top: 2rem;}
</style>
""", unsafe_allow_html=True)

for key, default in {"history": [], "current": None, "pending": None}.items():
    st.session_state.setdefault(key, default)


# ---------------- Helpers ----------------
def describe_step(step) -> str:
    icon = "❌" if step.error else TOOL_ICONS.get(step.tool, "🔧")
    arg = next(iter(step.args.values()), "") if step.args else ""
    label = TOOL_LABELS.get(step.tool, step.tool)
    return f"{icon} **{label}**: {html.escape(str(arg))[:90]}  \n<span style='color:#6B7280'>→ {html.escape(step.summary)} · {step.seconds:.1f}s</span>"


def friendly_error(e: Exception) -> str:
    msg = str(e)
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return "⏳ The demo's free Gemini API limit was reached. Please wait a minute (or try again tomorrow)."
    return f"⚠️ Research failed: {msg[:300]}"


def run_research(question: str, max_steps: int) -> dict | None:
    with st.status("🔬 Researching...", expanded=True) as status:
        try:
            agent = run_agent(question, max_steps=max_steps,
                              on_step=lambda s: st.markdown(f"<div class='step'>{describe_step(s)}</div>",
                                                            unsafe_allow_html=True))
            status.update(label="✍️ Writing the report...")
            st.markdown("✍️ **Writing the report** from the sources that were read")
            report = write_report(question, agent.sources)
            st.markdown("🔍 **Checking citations**: IDs, numbers and key words against each cited source")
        except Exception as e:
            status.update(label="Research failed", state="error")
            st.error(friendly_error(e))
            return None
        flagged = len(report.flagged)
        status.update(label=f"✅ Done: {len(agent.steps)} steps, {len(agent.sources)} sources, "
                            f"{len(report.findings)} findings" + (f", {flagged} flagged" if flagged else ""),
                      state="complete", expanded=False)
    return {"question": question, "agent": agent, "report": report,
            "markdown": to_markdown(report, agent.sources)}


def render_sources(res: dict) -> None:
    agent, report = res["agent"], res["report"]
    numbers = {sid: i for i, sid in enumerate(citation_order(report), start=1)}
    ordered = sorted(agent.sources.items(), key=lambda kv: (kv[0] not in numbers, numbers.get(kv[0], 0)))
    if not ordered:
        st.info("No sources were retrieved.")
        return
    st.caption(f"{len(numbers)} cited · {len(ordered) - len(numbers)} read but not cited")
    for sid, s in ordered:
        cited = sid in numbers
        num = f"[{numbers[sid]}]" if cited else ""
        warn = "".join(f"<div class='src-warn'>⚠️ {html.escape(w)}</div>" for w in s.warnings)
        meta = html.escape(s.meta) if s.meta else ""
        st.markdown(f"""<div class="src{'' if cited else ' uncited'}">
  <div class="src-head"><span class="src-num">{num}</span>
    <span class="src-title"><a href="{html.escape(s.url)}" target="_blank">{html.escape(s.title)}</a></span>
    <span class="kind">{KIND_BADGES.get(s.kind, s.kind)}</span></div>
  <div class="src-meta">{meta}{' · ' if meta else ''}{html.escape(s.url)}{'' if cited else ' · read, not cited'}</div>
  {warn}</div>""", unsafe_allow_html=True)


def render_result(res: dict, idx: int) -> None:
    agent, report = res["agent"], res["report"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Agent steps", len(agent.steps))
    c2.metric("Sources read", len(agent.sources))
    c3.metric("Findings", len(report.findings))
    c4.metric("Flagged by checks", len(report.flagged))
    if agent.stopped_reason == "step_limit":
        st.warning("The agent reached its step limit, so the report uses what it found up to that point.")

    tab_report, tab_sources, tab_steps = st.tabs(["📝 Report", "📚 Sources", "🧭 Agent steps"])
    with tab_report:
        st.markdown(res["markdown"])
        name = re.sub(r"[^a-z0-9]+", "-", report.title.lower()).strip("-")[:60] or "report"
        st.download_button("⬇️ Download report (Markdown)", res["markdown"], file_name=f"{name}.md",
                           mime="text/markdown", key=f"dl_{idx}")
    with tab_sources:
        render_sources(res)
    with tab_steps:
        if not agent.steps:
            st.info("The agent answered without using tools.")
        for i, step in enumerate(agent.steps, start=1):
            st.markdown(f"<div class='step'>{i}. {describe_step(step)}</div>", unsafe_allow_html=True)
        st.caption(f"Stopped because: {'it had enough information' if agent.stopped_reason == 'answered' else 'step limit reached'}.")


# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("### 🔬 How it works")
    st.markdown("1. The **agent** decides which tools to use: Wikipedia, arXiv papers, web pages\n"
                "2. It reads sources until it can answer\n"
                "3. A **report** is written from those sources only\n"
                "4. Every citation is **checked**: real source? numbers present?")
    with st.expander("⚙️ Settings"):
        max_steps = st.slider("Max agent steps", 3, 10, MAX_STEPS,
                              help="Upper limit on tool calls. More steps = more thorough, but slower.")
    # Filled in at the END of the script, so research finished in this run is listed too.
    history_box = st.container()
    st.divider()
    st.caption(f"[View source on GitHub]({GITHUB_URL})")

# ---------------- Header ----------------
st.markdown("""
<div class="hero">
  <h1>🔬 ResearchAgent</h1>
  <p>Ask a research question. An AI agent searches, reads and writes a report where every claim is cited and checked.</p>
  <span class="badge">🤖 Autonomous tool use</span>
  <span class="badge">📚 Wikipedia · arXiv · web</span>
  <span class="badge">📌 Checked citations</span>
  <span class="badge">🛡️ Injection-aware</span>
</div>
""", unsafe_allow_html=True)

# ---------------- Main ----------------
done = len(st.session_state.history)
limit_reached = done >= MAX_RESEARCH_PER_SESSION

typed = st.chat_input("Ask a research question...", disabled=limit_reached)
question = (typed or st.session_state.pending or "").strip()
st.session_state.pending = None

if question and not limit_reached:
    st.markdown(f"#### ❓ {html.escape(question)}")
    result = run_research(question, max_steps)
    if result:
        st.session_state.history.append(result)
        st.session_state.current = len(st.session_state.history) - 1
        render_result(result, st.session_state.current)
elif st.session_state.current is not None:
    res = st.session_state.history[st.session_state.current]
    st.markdown(f"#### ❓ {html.escape(res['question'])}")
    render_result(res, st.session_state.current)
else:
    st.markdown("##### 💡 Try a research question")
    cols = st.columns(2)
    for i, (icon, q) in enumerate(EXAMPLES):
        if cols[i % 2].button(f"{icon} {q}", key=f"ex_{i}", width="stretch"):
            st.session_state.pending = q
            st.rerun()
    st.markdown('<div class="footer">Research usually takes 20-60 seconds. You can watch each step as it happens.</div>',
                unsafe_allow_html=True)

if limit_reached:
    st.warning(f"This demo allows {MAX_RESEARCH_PER_SESSION} research questions per session. "
               f"Clone the [repo]({GITHUB_URL}) to run it with your own API key.")

with history_box:
    if st.session_state.history:
        st.markdown("### 🕘 This session")
        for i, res in enumerate(reversed(st.session_state.history)):
            real = len(st.session_state.history) - 1 - i
            if st.button(res["report"].title[:48], key=f"hist_{real}", width="stretch"):
                st.session_state.current = real
                st.rerun()
