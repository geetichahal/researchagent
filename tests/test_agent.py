"""Tests for the agent loop, using a scripted fake model and fake tools (no network, no API)."""

from types import SimpleNamespace

import pytest

from src import agent
from src.agent import SourceRegistry, execute_tool, run_agent
from src.tools import Source, ToolError
from google.genai import types

PAGE = Source("wikipedia", "Large language model", "https://en.wikipedia.org/wiki/Large_language_model",
              "A large language model is a model trained on a vast amount of text.")
PAPER = Source("arxiv", "Attention Is All You Need", "https://arxiv.org/abs/1706.03762", "Transformers...",
               meta="Ashish Vaswani (2017-06-12)")

FAKE_TOOLS = {
    "wikipedia_search": lambda q: [{"title": "Large language model", "snippet": "An LLM is..."}],
    "wikipedia_page": lambda t: PAGE,
    "arxiv_search": lambda q: [PAPER],
}


def call(name, **args):
    return types.FunctionCall(name=name, args=args, id=f"id-{name}")


def reply(calls=None, text=""):
    """A fake Gemini response: either tool calls or final text."""
    parts = [types.Part(function_call=c) for c in calls] if calls else [types.Part.from_text(text=text)]
    return SimpleNamespace(function_calls=calls or None, text=text,
                           candidates=[SimpleNamespace(content=types.Content(role="model", parts=parts))])


class FakeModel:
    """Returns scripted replies in order; records whether tools were allowed on each call."""

    def __init__(self, *replies, forever=None):
        self.replies, self.forever, self.tool_modes = list(replies), forever, []

    def generate_content(self, model, contents, config):
        mode = config.tool_config.function_calling_config.mode
        self.tool_modes.append(mode)
        if mode == "NONE":
            return reply(text="Final answer from what I found [S1].")
        if self.replies:
            return self.replies.pop(0)
        return self.forever()


@pytest.fixture
def fake_model(monkeypatch):
    def install(model):
        monkeypatch.setattr(agent, "get_client", lambda: SimpleNamespace(models=model))
        return model
    return install


def test_search_read_then_answer(fake_model):
    fake_model(FakeModel(
        reply([call("wikipedia_search", query="LLM")]),
        reply([call("wikipedia_page", title="Large language model")]),
        reply(text="An LLM is trained on lots of text [S1]."),
    ))
    res = run_agent("What is an LLM?", tools=FAKE_TOOLS)
    assert [s.tool for s in res.steps] == ["wikipedia_search", "wikipedia_page"]
    assert res.answer == "An LLM is trained on lots of text [S1]."
    assert res.sources["S1"].title == "Large language model" and res.stopped_reason == "answered"


def test_step_limit_forces_an_answer(fake_model):
    model = fake_model(FakeModel(forever=lambda: reply([call("wikipedia_search", query="again")])))
    res = run_agent("Loop forever?", max_steps=3, tools=FAKE_TOOLS)
    assert len(res.steps) == 3 and res.stopped_reason == "step_limit"
    assert res.answer.startswith("Final answer")
    assert model.tool_modes == ["AUTO", "AUTO", "AUTO", "NONE"]  # tools switched off for the last turn


def test_tool_error_is_reported_to_model_and_agent_continues(fake_model):
    def broken(title):
        raise ToolError("No Wikipedia article with that title.")
    fake_model(FakeModel(
        reply([call("wikipedia_page", title="Nonexistent")]),
        reply([call("wikipedia_page", title="Large language model")]),
        reply(text="Answer [S1]."),
    ))
    tools = dict(FAKE_TOOLS)
    pages = iter([broken, lambda t: PAGE])
    tools["wikipedia_page"] = lambda t: next(pages)(t)
    res = run_agent("q", tools=tools)
    assert [s.error for s in res.steps] == [True, False]
    assert res.answer == "Answer [S1]."


def test_several_tool_calls_in_one_turn(fake_model):
    fake_model(FakeModel(
        reply([call("wikipedia_page", title="Large language model"), call("arxiv_search", query="attention")]),
        reply(text="Done [S1][S2]."),
    ))
    res = run_agent("q", tools=FAKE_TOOLS)
    assert len(res.steps) == 2 and set(res.sources) == {"S1", "S2"}


def test_registry_reuses_ids_for_the_same_source():
    reg = SourceRegistry()
    assert reg.add(PAGE) == "S1" and reg.add(PAPER) == "S2" and reg.add(PAGE) == "S1"
    assert len(reg.by_id) == 2


def test_execute_tool_formats_and_registers():
    reg = SourceRegistry()
    text, summary = execute_tool("arxiv_search", {"query": "attention"}, reg, FAKE_TOOLS)
    assert "<untrusted_content" in text and "[S1] Attention Is All You Need - Ashish Vaswani (2017-06-12)" in text
    text, _ = execute_tool("wikipedia_search", {"query": "llm"}, reg, FAKE_TOOLS)
    assert "not citable" in text and len(reg.by_id) == 1  # search snippets get no ID


def test_execute_tool_bad_calls():
    reg = SourceRegistry()
    assert execute_tool("delete_files", {"query": "x"}, reg, FAKE_TOOLS)[0].startswith("Error: unknown tool")
    assert execute_tool("wikipedia_page", {}, reg, FAKE_TOOLS)[0].startswith("Error: missing argument")
