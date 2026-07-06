"""Query route: POST /query runs the agent and streams answer + sources (SSE)."""
import uuid
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage

from backend.agents import buildAgentGraph
from backend.api.answer_source import compute_answer_source
from backend.api.schemas.query import QueryRequest
from backend.api.sse import (
    StreamTextBuffer,
    answer_metadata_event,
    extract_chat_stream_text,
    sse_event,
)
from backend.core.config import Settings, getSettings

router = APIRouter(tags=["query"])

ANSWER_NODE = "answer"


async def _resolve_graph_async(
    body: QueryRequest, settings: Settings, request: Request
) -> tuple[Any, dict[str, Any], dict[str, Any], str]:
    """Async variant for graph fallback (getMcpTools is async)."""
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        from backend.tools.mcp_client import getMcpTools
        from backend.tools.web_search import getWebSearchTool

        mcp_tools = await getMcpTools(settings)
        graph = buildAgentGraph(
            settings=settings,
            mcp_tools=mcp_tools,
            web_tools=[getWebSearchTool()],
        )

    thread_id = body.thread_id or str(uuid.uuid4())
    user_id = body.user_id or ""
    sourced_pipeline = body.sourced_pipeline if body.sourced_pipeline is not None else True
    config: dict[str, Any] = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": user_id,
            "max_retrieval_docs": body.max_retrieval_docs,
            "use_tools": body.use_tools if body.use_tools is not None else True,
            "sourced_pipeline": sourced_pipeline,
        }
    }
    use_tools_req = body.use_tools if body.use_tools is not None else True
    initial_state: dict[str, Any] = {
        "query": body.query,
        "messages": [HumanMessage(content=body.query)],
        "tool_results": [],
        "tool_calls_used": [],
        "web_sources": [],
        "sources": [],
        "retrieved_docs": [],
        "sourced_pipeline": sourced_pipeline,
        "request_use_tools": use_tools_req,
    }
    return graph, config, initial_state, thread_id


async def _stream_answer_sse(
    graph: Any,
    initial_state: dict[str, Any],
    config: dict[str, Any],
    *,
    settings: Settings,
    thread_id: str,
) -> AsyncIterator[str]:
    buf = StreamTextBuffer(max_chars=140, min_chars=40)

    async for event in graph.astream_events(initial_state, config, version="v2"):
        if event.get("event") != "on_chat_model_stream":
            continue
        meta = event.get("metadata") or {}
        if meta.get("langgraph_node") != ANSWER_NODE:
            continue
        data = event.get("data") or {}
        ch = data.get("chunk")
        text = extract_chat_stream_text(ch)
        if not text:
            continue
        for chunk in buf.feed(text):
            # Trim trailing whitespace/newlines so terminal output is tighter;
            # internal newlines from the model are preserved.
            yield sse_event("message", chunk.rstrip())

    tail = buf.flush()
    if tail:
        yield sse_event("message", tail.rstrip())

    # Metadata at end (best-effort). Requires checkpointer; fallback graph may not support it.
    final_values: dict[str, Any] = {}
    try:
        snap = await graph.aget_state(config)
        if isinstance(snap.values, dict):
            final_values = snap.values
    except Exception:
        final_values = {}

    answer_source = compute_answer_source(final_values) if final_values else "unsourced"
    sources = final_values.get("sources") or []
    web_sources = final_values.get("web_sources") or []
    tool_calls_used = final_values.get("tool_calls_used") or []
    refinement_rounds = final_values.get("refinement_rounds")
    sources_for_response = sources if answer_source == "document" else []

    yield sse_event(
        "metadata",
        answer_metadata_event(
            thread_id=thread_id,
            answer_source=answer_source,
            sources=[
                {"content": s.get("content", ""), "metadata": s.get("metadata", {})}
                if isinstance(s, dict)
                else {"content": str(s), "metadata": {}}
                for s in sources_for_response
            ],
            web_sources=web_sources,
            tool_calls_used=tool_calls_used,
            refinement_rounds=refinement_rounds,
        ),
    )
    yield sse_event("done", "[DONE]")


@router.post(
    "/query",
    response_model=None,
    summary="Run agent query",
    responses={
        200: {
            "description": "Server-Sent Events (text/event-stream) streaming response.",
            "content": {
                "text/event-stream": {
                    "schema": {"type": "string", "format": "binary"},
                    "example": "event: message\\ndata: Hello world\\n\\nevent: done\\ndata: [DONE]\\n\\n",
                },
            },
        }
    },
)
async def postQuery(
    request: Request, body: QueryRequest, settings: Settings = Depends(getSettings)
) -> StreamingResponse:
    """Run the agent; always stream as SSE."""
    graph, config, initial_state, thread_id = await _resolve_graph_async(body, settings, request)

    return StreamingResponse(
        _stream_answer_sse(
            graph,
            initial_state,
            config,
            settings=settings,
            thread_id=thread_id,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
