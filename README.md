# AI Research Assistant

An AI agent that researches a topic on its own: it decides which tools to use (Wikipedia search, Wikipedia articles, arXiv research papers), reads the results, decides what to look up next, and writes a structured report in which every claim cites a source it actually read.

## How it works

1. **Tools** – `wikipedia_search`, `wikipedia_page` and `arxiv_search`, using free public APIs. Every result is a `Source` (title, URL, text), so claims can be traced back to where they came from
2. **Agent loop** – Gemini function calling: the model chooses a tool and its arguments, sees the result, and repeats until it has enough information (with a step limit)
3. **Cited report** – a structured summary where citations are checked against the sources the agent actually retrieved
4. **Safety** – a web-page reader that can't be pointed at private networks, and prompt-injection defences (retrieved text is treated as data, not instructions)
5. **UI** – Streamlit app that shows the agent's steps live
6. **Evaluation** – questions with known answers, citation accuracy, and steps used

## Tools

| Tool | API | Returns |
|---|---|---|
| `wikipedia_search(query)` | MediaWiki search API | Article titles + snippets, so the agent can pick the right article |
| `wikipedia_page(title)` | MediaWiki extracts API | Plain article text (first ~6,000 characters), follows redirects |
| `arxiv_search(query)` | arXiv API (Atom XML) | Paper titles, authors, dates, abstracts and links |

The tools follow each API's usage rules: a descriptive User-Agent for Wikipedia and at most one request every 3 seconds for arXiv. Parsing is separate from downloading, so it is tested offline with sample responses.

## Tech stack

Python · Google Gemini API (function calling) · requests · Streamlit

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your Gemini API key
```

Try the tools:

```bash
python -m src.tools "large language model agents"
```

Run the tests (offline by default; `-m network` runs the live API tests):

```bash
pip install -r requirements-dev.txt
pytest
pytest -m network
```
