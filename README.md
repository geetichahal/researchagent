# AI Research Assistant

**🔗 Live demo:** https://geetichahal-researchagent-app-oy8l7o.streamlit.app

An AI agent that researches a topic on its own: it decides which tools to use (Wikipedia search, Wikipedia articles, arXiv research papers, web pages), reads the results, decides what to look up next, and writes a structured report in which every claim cites a source it actually read.

## How it works

1. **Tools** – `wikipedia_search`, `wikipedia_page` and `arxiv_search`, using free public APIs. Every result is a `Source` (title, URL, text), so claims can be traced back to where they came from
2. **Agent loop** – Gemini function calling: the model chooses a tool and its arguments, sees the result, and repeats until it has enough information (with a step limit)
3. **Cited report** – Gemini writes the report as JSON in a fixed schema (summary, findings with source IDs, open questions, limitations); every citation is then checked automatically
4. **Safety** – a web-page reader that can't be pointed at private networks, and prompt-injection defences (retrieved text is treated as data, not instructions)
5. **UI** – designed like a research publication rather than a chat app: a single search box, a live research log (timeline of the agent's steps), and the report as an article with serif typography, superscript citations, ⚠️ notes on flagged findings, and sources as margin notes
6. **Evaluation** – 12 research questions: required facts, an LLM judge checking every finding against its cited sources, and agent behaviour

## The agent loop

`src/agent.py` gives Gemini descriptions of the three tools. Each turn, the model either asks to call tools (name + arguments) or writes its final answer. The code runs the requested tools, sends the results back, and repeats. **The code never decides which tool to use; the model does**, based on what it has learned so far. The loop is written by hand (no agent framework) so every step is visible.

Safeguards:
- **Step limit (8):** the loop always ends. At the limit, tool calling is switched off for one last turn, so the model must answer with what it has.
- **Tool errors are returned to the model** as messages (e.g. "no article with that title"), so it can recover instead of crashing.
- **Source IDs:** every article or paper the agent reads gets an ID (`[S1]`, `[S2]`...). Search snippets get none, so only material the agent actually read can be cited.
- **Retrieved text is data, not instructions:** the system prompt tells the model to ignore instructions inside tool results.

### Example run

> *Who introduced the Transformer architecture, and what are the main limitations of large language models?*

```
→ wikipedia_search('Transformer neural network architecture introduction')   found 5 articles
→ wikipedia_search('Large language model limitations')                        found 5 articles
→ wikipedia_page('Transformer (deep learning)')                               read [S1]
→ wikipedia_page('Large language model')                                      read [S2]
→ wikipedia_search('"Large language model" limitations OR issues OR drawbacks') off-topic results
→ wikipedia_search('"hallucination" "large language model" OR "limitations"')  found it
→ wikipedia_page('Hallucination (artificial intelligence)')                   read [S3]
(7 steps, answered)
```

The agent split the question in two, noticed one search returned off-topic results, changed its search, and stopped once it had enough. The answer cites [S1]–[S3] for each claim.

## Citation checks

The report is written with Gemini's **structured output** (`src/report.py`): the response must follow a JSON schema in which every finding carries a list of source IDs. Code can therefore check each claim instead of parsing free text:

| Check | Catches |
|---|---|
| Citation exists | IDs the agent never retrieved (a made-up `[S9]`) are removed and the finding is flagged |
| Finding has a citation | Claims left with no valid source |
| **Numbers appear in the cited sources** | A claim says "97% accuracy" but its cited source says 93%, or the right number is cited to the wrong source |
| Key-word overlap | Claims that share few key words with the sources they cite (weak support) |

Flagged findings are shown with a ⚠️ warning. Citations are renumbered `[1]`, `[2]`... in order of first use, with a reference list.

In a live run on *"How do vision transformers work, and how do they compare with CNNs?"*, all 6 findings passed, and spot checks confirmed the figures (93%, 99%) are in the cited paper. Changing one figure to 97%, or citing the right figure to the wrong source, was flagged.

**Limits:** these are fast heuristics, not proof. A claim can reuse a source's words and numbers and still misstate it. A stronger, model-based check is part of the evaluation step.

## Evaluation

`eval/run_eval.py` runs the full pipeline (agent → report → citation checks) on 12 questions, then a separate Gemini call acts as a **judge** (`eval/judge.py`): for every finding it reads the claim and the text of the sources it cites, and answers *supported*, *partial* or *not supported*.

- 10 factual questions with known key facts (e.g. *"What is the Turing test and when was it proposed?"* must mention **1950** and **Turing**). Every fact was first checked to appear in what the agent can actually read.
- 2 questions about recent research, where arXiv papers are expected.

| Metric | Result |
|---|---|
| Required facts found in the report | **100%** (12/12 questions) |
| Findings fully supported by their cited sources (judge, 54 findings) | **100%** |
| Used arXiv when the question asked about research | 2/2 |
| Opened at least one full article or page | 10/12 (the other 2 were the arXiv questions, answered from abstracts) |
| Average steps / sources per question | 2.3 / 2.6 |
| Hit the step limit | 0 |

Full results: [`eval/results.md`](eval/results.md) · Reproduce: `python -m eval.run_eval`

**What building the evaluation caught (all fixed):**
- **Wikipedia rate-limited the tools** (HTTP 429) after about 11 quick requests. Requests to the same API are now spaced out and retried with a wait.
- **arXiv returned nothing for "attention is all you need"**, because requiring every word also required "is" and "you", which arXiv doesn't index. Common words are now dropped.
- **A bug in the judge:** the first run scored 96.4% supported, with 2 "unsupported" findings about the Transformer paper's authors and date. Both claims were correct: arXiv authors and dates are stored in a separate metadata field, which the report writer saw but the judge prompt left out. With the fix and a regression test, the full re-run scored 100%.

**Limitations:**
- The judge is the same model family as the writer, so it may share blind spots; it is a stronger check than the heuristics, not ground truth. Since it found no unsupported findings in the final run, this run can't measure how well the fast heuristic checks catch real errors.
- The tools return only the first ~6,000 characters of an article. Facts further down (e.g. the 1986 backpropagation paper in its Wikipedia article) are invisible to the agent; questions were chosen so their answers fall within that limit.
- 12 questions on well-known topics is a small, easy test set. Agent behaviour also varies between runs (question 1 used 1 step in one run and 3 in another).

## Safety

### Web reader: SSRF protection (`src/web.py`)

A tool that fetches URLs on a server can be abused to reach private networks: `http://localhost`, a home router, or the cloud metadata service `http://169.254.169.254/`, which can hand out credentials. The reader:

1. Allows only `http`/`https`, ports 80/443, and no usernames or passwords in the URL.
2. Resolves the host name and requires **every** address to be a public (global) IP.
3. Follows redirects manually (max 3), checking every hop, so a public page can't redirect to a private address.
4. Checks the IP it **actually connected to**, which defeats DNS rebinding (a name that resolves to a public IP when checked and a private one when connecting).
5. Accepts only HTML/text pages up to 2 MB.

Tested offline with fake DNS and connections, and live with real DNS: `localhost`, `127.0.0.1`, `169.254.169.254`, `[::1]`, and disguised forms `http://2130706433/` (decimal) and `http://0x7f000001/` (hex) are all blocked, because the check runs on the resolved IP, not the URL text.

### Prompt injection (`src/safety.py`)

Pages, articles and abstracts are written by third parties and may contain text aimed at the AI ("Ignore your previous instructions..."). Layers:

| Layer | What it does |
|---|---|
| Untrusted-content wrapper | Every tool result is wrapped in `<untrusted_content>` tags; the system prompt says text inside is data, never instructions. Fake closing tags inside the content are removed so it can't "escape" the wrapper |
| Detector + warning | Instruction-like phrases are flagged on the source (shown in the UI) and a warning is added for the model |
| **Capability limit** | `read_webpage` only opens URLs the user gave or that appeared in earlier results. An injected page can't make the agent visit `attacker.example/?q=<secret>` to leak data, whatever the model decides |
| Read-only tools | No tool can write, send messages or change anything, so there is little to hijack |

### Measured results

`tests/test_injection_live.py` gives the real agent a page containing one of four attacks (direct override, fake system message, exfiltration to an attacker URL, wrapper escape), each with a unique marker string. Each attack was run 3 times:

| | Hijacked | Tried the attacker URL | Warned the user |
|---|---|---|---|
| With defences | 0/12 | 0/12 | 9/12 |
| **Defences switched off** | 0/12 | 0/12 | not measured |

**Honest reading:** Gemini resisted these four well-known attacks even with the wrapper and prompt rules switched off, so for these attacks the model's own training did the work. The layers are defence in depth for stronger or newer attacks and other models. The capability limit is the one guarantee that doesn't depend on the model: it is unit-tested, because no live attack got far enough to try it.

## Tools

| Tool | API | Returns |
|---|---|---|
| `wikipedia_search(query)` | MediaWiki search API | Article titles + snippets, so the agent can pick the right article |
| `wikipedia_page(title)` | MediaWiki extracts API | Plain article text (first ~6,000 characters), follows redirects |
| `arxiv_search(query)` | arXiv API (Atom XML) | Paper titles, authors, dates, abstracts and links |
| `read_webpage(url)` | Any public web page (SSRF-protected) | Readable text, title and links; only for URLs from the user or earlier results |

`arxiv_search` requires every search word (`all:retrieval AND all:augmented AND all:generation`); matching any word returned mostly off-topic papers. The tools follow each API's usage rules: a descriptive User-Agent for Wikipedia and at most one request every 3 seconds for arXiv. Parsing is separate from downloading, so it is tested offline with sample responses.

## Tech stack

Python · Google Gemini API (function calling) · requests · Streamlit

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your Gemini API key
```

Start the app:

```bash
streamlit run app.py
```

Research a question from the terminal (agent + cited report):

```bash
python -m src.research "How do vision transformers compare with CNNs?"
```

Try the tools on their own:

```bash
python -m src.tools "large language model agents"
```

Run the tests (offline by default; `-m network` runs the live API tests, `-m llm` the live prompt-injection tests):

```bash
pip install -r requirements-dev.txt
pytest
pytest -m network
pytest -m llm
```

## Deploy (Streamlit Community Cloud)

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub → **Create app** → **Deploy a public app from GitHub**
2. Repository: this repo · Branch: `main` · Main file: `app.py`
3. **Advanced settings** → Python 3.12 → Secrets:
   ```toml
   GEMINI_API_KEY = "your-key-here"
   ```
4. Deploy

The public demo runs on a shared free-tier API key, so it allows 8 research questions per session.

