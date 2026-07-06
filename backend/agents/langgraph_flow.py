"""
LangGraph agent: build and compile with checkpointer (STM) and store (LTM).
Flow: START → recover_legacy → remember → router → (retriever | skip_retriever) → after_rag_join →
  (answer | reasoning_mcp | reasoning_web | reasoning_legacy) → tool loops as needed → answer → summarize.
"""
from typing import Annotated, Any, Optional, TypedDict

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages

from backend.agents import nodes as agent_nodes
from backend.graph_routing import (
    route_after_recover,
    route_after_reasoning_legacy,
    route_after_reasoning_mcp,
    route_after_reasoning_web,
    route_after_router,
    route_after_tool,
    route_post_rag,
)
from backend.core.config import Settings, getSettings


class AgentState(TypedDict, total=False):
    """State for the agent graph; messages use add_messages for checkpointer."""

    messages: Annotated[list[BaseMessage], add_messages]
    pending_ai_message: Any  # AIMessage | None; checkpoint-serializable
    summary: str
    query: str
    request_use_tools: bool  # per-request cap from API; copied into state for routing
    router_use_rag: bool
    router_use_tools: bool
    router_use_web: bool
    retrieved_docs: list
    tool_results: list
    tool_calls_used: list
    sources: list
    retrieval_from_documents: bool
    final_answer: str
    refinement_rounds: int
    last_tool_phase: str  # "mcp" | "web"
    sourced_pipeline: bool
    web_sources: list


def buildAgentGraph(
    *,
    checkpointer: Any = None,
    store: Any = None,
    mcp_tools: Optional[list] = None,
    web_tools: Optional[list] = None,
    settings: Optional[Settings] = None,
):
    """Build and compile the agent StateGraph with optional checkpointer and store."""
    settings = settings or getSettings()
    mcp_tools = mcp_tools or []
    web_tools = web_tools or []

    builder = StateGraph(AgentState)

    async def remember(state: dict, config: RunnableConfig):
        return await agent_nodes.rememberNode(state, config, store=store, settings=settings)

    async def router(state: dict, config: RunnableConfig):
        return await agent_nodes.routerNode(state, config, settings=settings)

    async def retriever(state: dict, config: RunnableConfig):
        return await agent_nodes.retrieverNode(state, config, settings=settings)

    async def skip_retriever(state: dict, config: RunnableConfig):
        return await agent_nodes.skipRetrieverNode(state, config)

    async def after_rag_join(state: dict, config: RunnableConfig):
        """Merge point after retriever or skip_retriever; no state change."""
        return {}

    async def reasoning_mcp(state: dict, config: RunnableConfig):
        cfg = config.get("configurable") or {}
        use_tools = cfg.get("use_tools", True)
        active = mcp_tools if use_tools else []
        return await agent_nodes.reasoningMcpNode(state, config, tools=active, settings=settings, store=store)

    async def reasoning_web(state: dict, config: RunnableConfig):
        return await agent_nodes.reasoningWebNode(state, config, tools=web_tools, settings=settings, store=store)

    async def reasoning_legacy(state: dict, config: RunnableConfig):
        cfg = config.get("configurable") or {}
        use_tools = cfg.get("use_tools", True)
        merged = [*mcp_tools, *web_tools] if use_tools else []
        return await agent_nodes.reasoningLegacyNode(state, config, tools=merged, settings=settings, store=store)

    async def tool(state: dict, config: RunnableConfig):
        return await agent_nodes.toolNode(state, config, settings=settings)

    async def answer(state: dict, config: RunnableConfig):
        return await agent_nodes.answerNode(state, config, store=store, settings=settings)

    async def summarize(state: dict, config: RunnableConfig):
        return await agent_nodes.summarizeNode(state, config, settings=settings)

    async def recover_legacy(state: dict, config: RunnableConfig):
        return await agent_nodes.recoverLegacyToolCallsNode(state, config)

    def should_summarize(state: dict) -> str:
        if not settings.stm_summarize_after_messages:
            return "no"
        messages = state.get("messages") or []
        keep_last_n = max(0, getattr(settings, "stm_keep_last_n", 0))
        removable_count = max(0, len(messages) - keep_last_n)
        # Avoid expensive summarization when only a tiny number of messages would be compacted.
        min_removable_for_summary = 5
        over_threshold = len(messages) > settings.stm_summarize_after_messages
        return "yes" if (over_threshold and removable_count >= min_removable_for_summary) else "no"

    builder.add_node("recover_legacy", recover_legacy)
    builder.add_node("remember", remember)
    builder.add_node("router", router)
    builder.add_node("retriever", retriever)
    builder.add_node("skip_retriever", skip_retriever)
    builder.add_node("after_rag_join", after_rag_join)
    builder.add_node("reasoning_mcp", reasoning_mcp)
    builder.add_node("reasoning_web", reasoning_web)
    builder.add_node("reasoning_legacy", reasoning_legacy)
    builder.add_node("tool", tool)
    builder.add_node("answer", answer)
    builder.add_node("summarize", summarize)

    builder.add_edge(START, "recover_legacy")
    builder.add_conditional_edges(
        "recover_legacy",
        route_after_recover,
        {"tool": "tool", "remember": "remember"},
    )
    builder.add_edge("remember", "router")
    builder.add_conditional_edges(
        "router",
        route_after_router,
        {"retriever": "retriever", "skip_retriever": "skip_retriever"},
    )
    builder.add_edge("retriever", "after_rag_join")
    builder.add_edge("skip_retriever", "after_rag_join")
    builder.add_conditional_edges(
        "after_rag_join",
        route_post_rag,
        {
            "answer": "answer",
            "reasoning_mcp": "reasoning_mcp",
            "reasoning_web": "reasoning_web",
            "reasoning_legacy": "reasoning_legacy",
        },
    )
    builder.add_conditional_edges(
        "reasoning_mcp",
        route_after_reasoning_mcp,
        {"tool": "tool", "reasoning_web": "reasoning_web", "answer": "answer"},
    )
    builder.add_conditional_edges(
        "reasoning_web",
        route_after_reasoning_web,
        {"tool": "tool", "answer": "answer"},
    )
    builder.add_conditional_edges(
        "reasoning_legacy",
        route_after_reasoning_legacy,
        {"tool": "tool", "answer": "answer"},
    )
    builder.add_conditional_edges(
        "tool",
        route_after_tool,
        {"reasoning_mcp": "reasoning_mcp", "reasoning_web": "reasoning_web", "reasoning_legacy": "reasoning_legacy"},
    )
    builder.add_conditional_edges("answer", should_summarize, {"yes": "summarize", "no": END})
    builder.add_edge("summarize", END)

    return builder.compile(checkpointer=checkpointer, store=store)
