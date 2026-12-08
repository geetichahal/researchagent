# AI Research Assistant

An AI agent that researches a topic on its own: it decides which tools to use (Wikipedia search, Wikipedia articles, arXiv research papers), reads the results, decides what to look up next, and writes a structured report in which every claim cites a source it actually read.

## How it works

1. **Tools** – `wikipedia_search`, `wikipedia_page` and `arxiv_search`, using free public APIs. Every result is a `Source` (title, URL, text), so claims can be traced back to where they came from
2. **Agent loop** – Gemini function calling: the model chooses a tool and its arguments, sees the result, and repeats until it has enough information (with a step limit)
3. **Cited report** – a structured summary where citations are checked against the sources the agent actually retrieved
4. **Safety** – a web-page reader that can't be pointed at private networks, and prompt-injection defences (retrieved text is treated as data, not instructions)
5. **UI** – Streamlit app that shows the agent's steps live
6. **Evaluation** – questions with known answers, citation accuracy, and steps used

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

## Tools

| Tool | API | Returns |
|---|---|---|
| `wikipedia_search(query)` | MediaWiki search API | Article titles + snippets, so the agent can pick the right article |
| `wikipedia_page(title)` | MediaWiki extracts API | Plain article text (first ~6,000 characters), follows redirects |
| `arxiv_search(query)` | arXiv API (Atom XML) | Paper titles, authors, dates, abstracts and links |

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

Ask the agent a research question:

```bash
python -m src.agent "What is retrieval-augmented generation and why is it useful?"
```

Try the tools on their own:

```bash
python -m src.tools "large language model agents"
```

Run the tests (offline by default; `-m network` runs the live API tests):

```bash
pip install -r requirements-dev.txt
pytest
pytest -m network
```
