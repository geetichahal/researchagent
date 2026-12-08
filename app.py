"""Streamlit web app for the AI Research Assistant.

Designed like a research publication rather than a chat app:
  - start page: one search box, example topics, recent research
  - while working: a live research log (timeline of the agent's steps)
  - result: the report as an article, with sources as margin notes

Run with:  streamlit run app.py
"""

import html
import os
import re
from datetime import date
from pathlib import Path

import streamlit as st

from src.agent import MAX_STEPS, run_agent
from src.report import citation_order, to_markdown, write_report

st.set_page_config(page_title="ResearchAgent", page_icon="📜", layout="wide", initial_sidebar_state="collapsed")

MAX_RESEARCH_PER_SESSION = 8   # each research uses ~5-12 API calls on a shared free-tier key
GITHUB_URL = "https://github.com/geetichahal/research-assistant"
STEP_TEXT = {"wikipedia_search": "Searched Wikipedia", "wikipedia_page": "Read article",
             "arxiv_search": "Searched arXiv", "read_webpage": "Read web page"}
KIND_TEXT = {"wikipedia": "Wikipedia", "arxiv": "arXiv", "web": "Web"}
EXAMPLES = [
    "What is retrieval-augmented generation and why is it useful?",
    "How do vision transformers compare with CNNs?",
    "What are AI agents and their main risks?",
    "How has AlphaFold changed protein structure prediction?",
    "How can large language models be made smaller and faster?",
    "What are the environmental costs of training large AI models?",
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

# ---------------- Styling: a quiet, paper-like publication ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;0,8..60,700;1,8..60,400&family=Inter:wght@400;500;600&display=swap');
:root {--ink:#1C1B19; --muted:#6B675F; --rule:#E2DCCF; --accent:#1F5F4A; --warn:#8A5A00; --warn-bg:#FBF1DC;}
html, body, [class*="css"], .stMarkdown, p, li {font-family: 'Source Serif 4', Georgia, serif;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], header [data-testid="stToolbar"] {display: none;}
.block-container {max-width: 1080px; padding-top: 2.5rem;}
.sans {font-family: 'Inter', system-ui, sans-serif;}
.kicker {font-family: 'Inter', sans-serif; font-size: .72rem; letter-spacing: .14em; text-transform: uppercase;
  color: var(--accent); font-weight: 600;}
.masthead {text-align: center; margin: 2.5rem 0 1.6rem 0;}
.masthead h1 {font-size: 3.1rem; font-weight: 700; letter-spacing: -.02em; margin: .35rem 0 .4rem 0; color: var(--ink);}
.masthead p {color: var(--muted); font-style: italic; font-size: 1.12rem; margin: 0;}
.recent {border-top: 1px solid var(--rule); margin-top: 2rem; padding-top: 1rem;}
.small-muted {color: var(--muted); font-size: .85rem; font-family: 'Inter', sans-serif;}

/* Research log (timeline) */
.log {position: relative; margin-left: .4rem; padding-left: 1.3rem; border-left: 2px solid var(--rule);}
.log-item {position: relative; margin: 0 0 1.05rem 0; font-family: 'Inter', sans-serif; font-size: .86rem; line-height: 1.35;}
.log-item::before {content: ""; position: absolute; left: -1.72rem; top: .28rem; width: .7rem; height: .7rem;
  border-radius: 50%; background: var(--accent); border: 2px solid #FAF8F3;}
.log-item.err::before {background: #B42318;}
.log-item.warn::before {background: #C98A04;}
.log-item.live::before {background: #FAF8F3; border: 2px solid var(--accent); animation: pulse 1.1s ease-in-out infinite;}
@keyframes pulse {0%,100% {transform: scale(.85); opacity: .5;} 50% {transform: scale(1.15); opacity: 1;}}
.log-item b {color: var(--ink); font-weight: 600;}
.log-item .q {color: var(--ink);}
.log-item .r {color: var(--muted); font-size: .8rem; display: block; margin-top: .1rem;}

/* Article */
.article h1.title {font-size: 2.45rem; line-height: 1.15; font-weight: 700; letter-spacing: -.015em; margin: .5rem 0 .6rem 0;}
.byline {font-family: 'Inter', sans-serif; color: var(--muted); font-size: .84rem; padding-bottom: 1rem;
  border-bottom: 1px solid var(--rule); margin-bottom: 1.3rem;}
.lede {font-size: 1.22rem; line-height: 1.6; color: #2A2824; margin-bottom: 1.6rem;}
.article h2 {font-size: 1.05rem; font-family: 'Inter', sans-serif; text-transform: uppercase; letter-spacing: .1em;
  color: var(--accent); margin: 1.8rem 0 .8rem 0; font-weight: 600;}
.finding {display: flex; gap: .9rem; margin-bottom: 1rem; font-size: 1.06rem; line-height: 1.62;}
.finding .n {font-family: 'Inter', sans-serif; color: var(--muted); font-size: .8rem; padding-top: .3rem; min-width: 1.2rem;}
.article sup a {color: var(--accent); text-decoration: none; font-family: 'Inter', sans-serif; font-size: .72rem; font-weight: 600;}
.flag {display: block; margin-top: .3rem; font-family: 'Inter', sans-serif; font-size: .78rem; color: var(--warn);
  background: var(--warn-bg); border-radius: 4px; padding: .2rem .5rem; width: fit-content;}
.note {background: #F1EDE4; border-radius: 6px; padding: .9rem 1.1rem; font-size: .98rem; line-height: 1.55;}
.article ul {margin-top: .2rem;} .article li {margin-bottom: .35rem; line-height: 1.55;}

/* Margin sources */
.margin {border-left: 1px solid var(--rule); padding-left: 1.2rem; position: sticky; top: 2rem;}
.margin h3 {font-family: 'Inter', sans-serif; font-size: .72rem; letter-spacing: .14em; text-transform: uppercase;
  color: var(--muted); margin: 0 0 .9rem 0; font-weight: 600;}
.ref {font-family: 'Inter', sans-serif; font-size: .82rem; line-height: 1.4; margin-bottom: .95rem; scroll-margin-top: 2rem;}
.ref .num {color: var(--accent); font-weight: 700; margin-right: .3rem;}
.ref a {color: var(--ink); text-decoration: none; font-weight: 500;} .ref a:hover {text-decoration: underline;}
.ref .meta {color: var(--muted); display: block; font-size: .75rem; margin-top: .1rem;}
.ref .warn {color: var(--warn); display: block; font-size: .75rem; margin-top: .15rem;}
.ref.dim a {color: var(--muted); font-weight: 400;}
.footer {text-align: center; color: var(--muted); font-size: .8rem; margin: 3rem 0 1rem 0; font-family: 'Inter', sans-serif;}
.footer a {color: var(--muted);}
</style>
""", unsafe_allow_html=True)

for key, default in {"history": [], "current": None, "pending": None}.items():
    st.session_state.setdefault(key, default)

esc = html.escape


# ---------------- Research log ----------------
def log_html(steps, extra: list[tuple[str, str, str]] = (), live: str | None = None) -> str:
    items = []
    for s in steps:
        arg = next(iter(s.args.values()), "") if s.args else ""
        cls = "err" if s.error else ("warn" if "⚠️" in s.summary else "")
        items.append(f'<div class="log-item {cls}"><b>{STEP_TEXT.get(s.tool, s.tool)}</b> '
                     f'<span class="q">“{esc(str(arg))[:70]}”</span>'
                     f'<span class="r">{esc(s.summary.replace("⚠️", "⚠"))} · {s.seconds:.1f}s</span></div>')
    for cls, title, detail in extra:
        items.append(f'<div class="log-item {cls}"><b>{esc(title)}</b><span class="r">{esc(detail)}</span></div>')
    if live:
        items.append(f'<div class="log-item live"><b>{esc(live)}</b></div>')
    return f'<div class="log">{"".join(items)}</div>'


def friendly_error(e: Exception) -> str:
    msg = str(e)
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return "The demo's free Gemini API limit was reached. Please wait a minute, or try again tomorrow."
    return f"Research failed: {msg[:300]}"


def run_research(question: str, max_steps: int) -> dict | None:
    st.markdown(f'<div class="kicker">Researching</div>'
                f'<h2 style="font-size:1.9rem;margin:.3rem 0 1.4rem 0">{esc(question)}</h2>', unsafe_allow_html=True)
    left, right = st.columns([1, 1.6], gap="large")
    with left:
        st.markdown('<div class="kicker" style="color:#6B675F">Research log</div>', unsafe_allow_html=True)
        log = st.empty()
    with right:
        note = st.empty()
    steps = []
    log.markdown(log_html(steps, live="Planning the research..."), unsafe_allow_html=True)
    note.markdown('<p class="small-muted">The agent decides which sources to look at. Each step appears '
                  'in the log as it happens. This usually takes 20–60 seconds.</p>', unsafe_allow_html=True)

    def on_step(step):
        steps.append(step)
        log.markdown(log_html(steps, live="Deciding what to do next..."), unsafe_allow_html=True)

    try:
        agent = run_agent(question, max_steps=max_steps, on_step=on_step)
        log.markdown(log_html(steps, live="Writing the report..."), unsafe_allow_html=True)
        report = write_report(question, agent.sources)
    except Exception as e:
        log.markdown(log_html(steps, [("err", "Stopped", friendly_error(e))]), unsafe_allow_html=True)
        st.error(friendly_error(e))
        return None
    return {"question": question, "agent": agent, "report": report,
            "markdown": to_markdown(report, agent.sources), "date": date.today()}


# ---------------- Article ----------------
def render_article(res: dict, idx: int) -> None:
    agent, report = res["agent"], res["report"]
    numbers = {sid: i for i, sid in enumerate(citation_order(report), start=1)}

    if st.button("← New research", key=f"back_{idx}", type="tertiary"):
        st.session_state.current = None
        st.rerun()

    main, margin = st.columns([2.3, 1], gap="large")
    with main:
        flagged = len(report.flagged)
        checks = "all citations checked" if not flagged else f"{flagged} finding{'s' if flagged > 1 else ''} flagged by checks"
        parts = [f'<div class="article"><div class="kicker">Research report</div>',
                 f'<h1 class="title">{esc(report.title)}</h1>',
                 f'<div class="byline">Researched by an AI agent · {res["date"].day} {res["date"]:%B %Y} · '
                 f'{len(agent.steps)} steps · {len(agent.sources)} sources read · {checks}</div>',
                 f'<div class="lede">{esc(report.summary)}</div>', '<h2>Key findings</h2>']
        for i, f in enumerate(report.findings, start=1):
            sups = "".join(f'<sup><a href="#ref-{idx}-{numbers[c]}">[{numbers[c]}]</a></sup>' for c in f.citations)
            flags = "".join(f'<span class="flag">⚠ {esc(flag)}</span>' for flag in f.flags)
            parts.append(f'<div class="finding"><span class="n">{i:02d}</span><div>{esc(f.text)}{sups}{flags}</div></div>')
        if report.open_questions:
            parts.append("<h2>Open questions</h2><ul>" + "".join(f"<li>{esc(q)}</li>" for q in report.open_questions) + "</ul>")
        if report.limitations:
            parts.append(f'<h2>Limitations</h2><div class="note">{esc(report.limitations)}</div>')
        if agent.stopped_reason == "step_limit":
            parts.append('<p class="small-muted" style="margin-top:1rem">The agent reached its step limit, '
                         'so this report uses what it had found by then.</p>')
        parts.append("</div>")
        st.markdown("".join(parts), unsafe_allow_html=True)

        st.write("")
        name = re.sub(r"[^a-z0-9]+", "-", report.title.lower()).strip("-")[:60] or "report"
        st.download_button("Download report (Markdown)", res["markdown"], file_name=f"{name}.md",
                           mime="text/markdown", key=f"dl_{idx}")
        with st.expander("How this report was made"):
            extra = [("", "Wrote the report", f"{len(report.findings)} findings from the sources above"),
                     ("warn" if flagged else "", "Checked every citation",
                      "IDs, numbers and key words compared with each cited source"
                      + (f" · {flagged} flagged" if flagged else " · nothing flagged"))]
            st.markdown(log_html(agent.steps, extra), unsafe_allow_html=True)

    with margin:
        refs = ['<div class="margin"><h3>Sources</h3>']
        for sid, n in numbers.items():
            s = agent.sources[sid]
            warn = "".join(f'<span class="warn">⚠ {esc(w)}</span>' for w in s.warnings)
            meta = f"{KIND_TEXT.get(s.kind, s.kind)}" + (f" · {esc(s.meta)}" if s.meta else "")
            refs.append(f'<div class="ref" id="ref-{idx}-{n}"><span class="num">{n}</span>'
                        f'<a href="{esc(s.url)}" target="_blank">{esc(s.title)}</a>'
                        f'<span class="meta">{meta}</span>{warn}</div>')
        uncited = [s for sid, s in agent.sources.items() if sid not in numbers]
        if uncited:
            refs.append('<h3 style="margin-top:1.4rem">Also consulted</h3>')
            for s in uncited:
                warn = "".join(f'<span class="warn">⚠ {esc(w)}</span>' for w in s.warnings)
                refs.append(f'<div class="ref dim"><a href="{esc(s.url)}" target="_blank">{esc(s.title)}</a>'
                            f'<span class="meta">{KIND_TEXT.get(s.kind, s.kind)}</span>{warn}</div>')
        if not agent.sources:
            refs.append('<p class="small-muted">No sources were found.</p>')
        refs.append("</div>")
        st.markdown("".join(refs), unsafe_allow_html=True)


# ---------------- Start page ----------------
def render_home(limit_reached: bool) -> str | None:
    _, mid, _ = st.columns([1, 2.6, 1])
    with mid:
        st.markdown('<div class="masthead"><div class="kicker">AI research assistant</div><h1>ResearchAgent</h1>'
                    '<p>Ask a question. An agent reads Wikipedia, arXiv papers and the web, '
                    'then writes a report where every claim is cited and checked.</p></div>',
                    unsafe_allow_html=True)
        with st.form("ask", border=False):
            text = st.text_area("Research question", placeholder="What do you want to research?",
                                label_visibility="collapsed", height=90, disabled=limit_reached)
            c1, c2 = st.columns([3, 1])
            with c1.expander("Options"):
                steps = st.slider("Maximum research steps", 3, 10, MAX_STEPS,
                                  help="More steps = more thorough, but slower.")
            submitted = c2.form_submit_button("Research →", type="primary", width="stretch", disabled=limit_reached)
        st.session_state.max_steps = steps
        if submitted and text.strip():
            return text.strip()

        st.markdown('<p class="small-muted" style="margin:1.2rem 0 .3rem 0">Or try one of these</p>',
                    unsafe_allow_html=True)
        pick = st.pills("Examples", EXAMPLES, selection_mode="single", key="example_pick",
                        label_visibility="collapsed", disabled=limit_reached, wrap=True)
        if pick:
            return pick

        if st.session_state.history:
            st.markdown('<div class="recent"><div class="kicker" style="color:#6B675F">Recent research</div></div>',
                        unsafe_allow_html=True)
            for i in reversed(range(len(st.session_state.history))):
                res = st.session_state.history[i]
                if st.button(f"{res['report'].title}", key=f"hist_{i}", type="tertiary"):
                    st.session_state.current = i
                    st.rerun()
        if limit_reached:
            st.info(f"This demo allows {MAX_RESEARCH_PER_SESSION} research questions per session. "
                    f"Clone the [repo]({GITHUB_URL}) to run it with your own API key.")
    return None


# ---------------- Page flow ----------------
limit_reached = len(st.session_state.history) >= MAX_RESEARCH_PER_SESSION

if st.session_state.pending:
    question = st.session_state.pending
    st.session_state.pending = None
    result = run_research(question, st.session_state.get("max_steps", MAX_STEPS))
    if result:
        st.session_state.history.append(result)
        st.session_state.current = len(st.session_state.history) - 1
        st.rerun()
elif st.session_state.current is not None:
    render_article(st.session_state.history[st.session_state.current], st.session_state.current)
else:
    asked = render_home(limit_reached)
    if asked and not limit_reached:
        st.session_state.pending = asked
        _ = st.session_state.pop("example_pick", None)  # assigned so Streamlit "magic" doesn't display it
        st.rerun()

st.markdown(f'<div class="footer">ResearchAgent · Gemini function calling over Wikipedia, arXiv and the web · '
            f'<a href="{GITHUB_URL}">Source on GitHub</a></div>', unsafe_allow_html=True)
