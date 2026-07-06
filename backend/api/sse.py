"""Server-Sent Events helpers for streaming responses."""
import json
import re
import time
import uuid
from typing import Any


def sse_data_line(payload: Any) -> str:
    """Format one SSE `data:` frame (JSON object or literal [DONE])."""
    if isinstance(payload, str):
        body = payload
    else:
        body = json.dumps(payload, ensure_ascii=False)
    return f"data: {body}\n\n"


def sse_event(event: str, data: Any) -> str:
    """
    Format an SSE event with explicit event type.

    Example:
      event: message
      data: Hello
    """
    if isinstance(data, str):
        body = data
    else:
        body = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\n" f"data: {body}\n\n"


def openai_chat_completion_chunk(
    *,
    chunk_id: str,
    created: int,
    model: str,
    content: str,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    """Single OpenAI-compatible chat.completion.chunk object."""
    return {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": ({"content": content} if content else {}),
                "finish_reason": finish_reason,
            }
        ],
    }


def new_chunk_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def now_created() -> int:
    return int(time.time())


def extract_chat_stream_text(chunk: Any) -> str:
    """Extract incremental text from an AIMessageChunk (or similar)."""
    if chunk is None:
        return ""
    content = getattr(chunk, "content", None)
    if content is None and isinstance(chunk, dict):
        content = chunk.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text", block.get("content", ""))))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content) if content is not None else ""


_FLUSH_PUNCT = re.compile(r"[.!?]\s$|[.!?]$|\n$")


class StreamTextBuffer:
    """
    Buffer token deltas and flush on safe boundaries to avoid broken words.

    - Flush on newline or sentence-ending punctuation.
    - Otherwise flush when buffer is large enough and contains whitespace.
    - Never split in the middle of an ASCII word if avoidable.
    """

    def __init__(self, *, max_chars: int = 120, min_chars: int = 30) -> None:
        self.max_chars = max_chars
        self.min_chars = min_chars
        self._buf: str = ""

    def feed(self, text: str) -> list[str]:
        if not text:
            return []
        self._buf += text
        out: list[str] = []

        # Flush immediately on strong boundaries (newline / sentence end).
        if len(self._buf) >= self.min_chars and _FLUSH_PUNCT.search(self._buf):
            out.append(self._buf)
            self._buf = ""
            return out

        # If buffer too large, flush up to last whitespace.
        if len(self._buf) >= self.max_chars:
            cut = self._buf.rfind(" ")
            if cut <= 0:
                # No whitespace; flush whole buffer (rare).
                out.append(self._buf)
                self._buf = ""
            else:
                out.append(self._buf[: cut + 1])
                self._buf = self._buf[cut + 1 :]
        return out

    def flush(self) -> str:
        s = self._buf
        self._buf = ""
        return s


def answer_metadata_event(
    *,
    thread_id: str,
    answer_source: str,
    sources: list[dict[str, Any]],
    web_sources: list[dict[str, Any]],
    tool_calls_used: list[dict[str, Any]],
    refinement_rounds: int | None,
) -> dict[str, Any]:
    """
    Compact metadata event for SSE clients.

    Frontend can use:
    - answer_source: document | web_search | tool | unsourced
    - sources: minimal list for citations (when document)
    - web_sources / tool_calls_used / refinement_rounds: optional UI details
    """
    return {
        "object": "answer.metadata",
        "thread_id": thread_id,
        "answer_source": answer_source,
        "sources": sources,
        "web_sources": web_sources,
        "tool_calls_used": tool_calls_used,
        "refinement_rounds": refinement_rounds,
    }
