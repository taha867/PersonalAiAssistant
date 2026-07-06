"""Tests for OpenAI-safe message history sanitization."""
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from backend.agents.nodes import _sanitize_messages_for_chat_api


def test_keeps_valid_tool_turn():
    ai = AIMessage(
        content="",
        tool_calls=[{"id": "call_1", "name": "x", "args": {}}],
    )
    tm = ToolMessage(content="ok", tool_call_id="call_1")
    out = _sanitize_messages_for_chat_api([HumanMessage(content="hi"), ai, tm])
    assert len(out) == 3


def test_drops_orphan_tool_after_human():
    tm = ToolMessage(content="orphan", tool_call_id="call_1")
    out = _sanitize_messages_for_chat_api([HumanMessage(content="hi"), tm])
    assert len(out) == 1


def test_drops_incomplete_assistant_tool_calls():
    ai = AIMessage(
        content="",
        tool_calls=[
            {"id": "a", "name": "x", "args": {}},
            {"id": "b", "name": "y", "args": {}},
        ],
    )
    tm = ToolMessage(content="only one", tool_call_id="a")
    out = _sanitize_messages_for_chat_api([HumanMessage(content="q"), ai, tm])
    # Incomplete turn removed: human only
    assert len(out) == 1
    assert isinstance(out[0], HumanMessage)
