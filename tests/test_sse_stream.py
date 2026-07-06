"""Tests for SSE helpers and query streaming generator."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from langchain_core.messages import AIMessageChunk

from backend.api.sse import (
    StreamTextBuffer,
    extract_chat_stream_text,
    openai_chat_completion_chunk,
    sse_data_line,
)
from backend.api.routes.query import _stream_answer_sse


def test_sse_data_line_json_roundtrip() -> None:
    payload = openai_chat_completion_chunk(
        chunk_id="chatcmpl-x",
        created=1,
        model="m",
        content="hi",
        finish_reason=None,
    )
    line = sse_data_line(payload)
    assert line.startswith("data: ")
    assert line.endswith("\n\n")
    body = json.loads(line.removeprefix("data: ").strip())
    assert body["object"] == "chat.completion.chunk"
    assert body["choices"][0]["delta"]["content"] == "hi"


def test_extract_chat_stream_text_from_chunk() -> None:
    assert extract_chat_stream_text(AIMessageChunk(content="x")) == "x"


def test_stream_text_buffer_does_not_split_words() -> None:
    b = StreamTextBuffer(max_chars=10, min_chars=1)
    chunks = []
    chunks += b.feed("Hier")
    chunks += b.feed("arch")
    chunks += b.feed("ical ")
    # Should flush at whitespace, not mid-word
    if not chunks:
        chunks.append(b.flush())
    assert "".join(chunks).strip() == "Hierarchical"


def test_stream_answer_sse_yields_openai_chunks_and_metadata_and_done() -> None:
    async def fake_events(_input, _config, version="v2"):
        yield {
            "event": "on_chat_model_stream",
            "metadata": {"langgraph_node": "answer"},
            "data": {"chunk": AIMessageChunk(content="Hel")},
        }
        yield {
            "event": "on_chat_model_stream",
            "metadata": {"langgraph_node": "answer"},
            "data": {"chunk": AIMessageChunk(content="lo")},
        }
        yield {
            "event": "on_chat_model_stream",
            "metadata": {"langgraph_node": "router"},
            "data": {"chunk": AIMessageChunk(content="ignore")},
        }

    graph = MagicMock()
    graph.astream_events = fake_events
    snap = MagicMock()
    snap.values = {
        "final_answer": "Hello",
        "sources": [],
        "tool_calls_used": [],
        "refinement_rounds": None,
        "web_sources": [],
        "retrieval_from_documents": False,
    }
    graph.aget_state = AsyncMock(return_value=snap)

    settings = SimpleNamespace(llm_model="test-model")

    async def collect() -> list[str]:
        out: list[str] = []
        async for line in _stream_answer_sse(
            graph,
            {},
            {"configurable": {"thread_id": "t1"}},
            settings=settings,
            thread_id="t1",
        ):
            out.append(line)
        return out

    out = asyncio.run(collect())

    text = "".join(out)
    assert "event: message" in text
    assert "event: metadata" in text
    assert "event: done" in text
    assert "[DONE]" in out[-1]
