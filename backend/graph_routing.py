"""
Pure routing helpers for the phased agent graph (no LangChain imports).
Router node sets router_use_rag / router_use_tools / router_use_web; route_post_rag fans out.
"""
from typing import Literal

_NO_DOC_ANSWER_PHRASE = "No answer found."


def doc_answer_sufficient(state: dict) -> bool:
    if not state.get("retrieval_from_documents"):
        return False
    fa = (state.get("final_answer") or "").strip()
    if not fa or fa == _NO_DOC_ANSWER_PHRASE:
        return False
    return True


def route_after_recover(state: dict) -> Literal["tool", "remember"]:
    if state.get("pending_ai_message") is not None:
        return "tool"
    return "remember"


def route_after_router(state: dict) -> Literal["retriever", "skip_retriever"]:
    """Run Self-RAG only when router requests private document retrieval."""
    if state.get("router_use_rag"):
        return "retriever"
    return "skip_retriever"


def route_post_rag(state: dict) -> Literal["answer", "reasoning_mcp", "reasoning_web", "reasoning_legacy"]:
    """
    After retriever or skip_retriever: choose next phase from router flags and pipeline mode.

    request_use_tools (from query body) caps router_use_tools when False.
    """
    req_tools = bool(state.get("request_use_tools", True))
    rt = bool(state.get("router_use_tools")) and req_tools
    rw = bool(state.get("router_use_web"))
    sourced = state.get("sourced_pipeline", True)

    if sourced:
        if rt:
            return "reasoning_mcp"
        if rw:
            return "reasoning_web"
        return "answer"

    # Legacy (sourced_pipeline false)
    if doc_answer_sufficient(state) and not rt and not rw:
        return "answer"
    if rt or rw:
        return "reasoning_legacy"
    return "answer"


def route_after_reasoning_mcp(state: dict) -> Literal["tool", "reasoning_web", "answer"]:
    pending = state.get("pending_ai_message")
    if pending is not None:
        tcs = getattr(pending, "tool_calls", None) or []
        if tcs:
            return "tool"
    if state.get("router_use_web"):
        return "reasoning_web"
    return "answer"


def route_after_reasoning_web(state: dict) -> Literal["tool", "answer"]:
    pending = state.get("pending_ai_message")
    if pending is not None:
        tcs = getattr(pending, "tool_calls", None) or []
        if tcs:
            return "tool"
    return "answer"


def route_after_reasoning_legacy(state: dict) -> Literal["tool", "answer"]:
    pending = state.get("pending_ai_message")
    if pending is not None:
        tcs = getattr(pending, "tool_calls", None) or []
        if tcs:
            return "tool"
    return "answer"


def route_after_tool(state: dict) -> Literal["reasoning_mcp", "reasoning_web", "reasoning_legacy"]:
    if not state.get("sourced_pipeline", True):
        return "reasoning_legacy"
    phase = state.get("last_tool_phase") or "mcp"
    if phase == "web":
        return "reasoning_web"
    return "reasoning_mcp"
