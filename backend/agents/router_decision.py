"""Structured router output for conditional RAG / tools / web phases."""
from pydantic import BaseModel, Field

ROUTER_SYSTEM = """You route a single user message for a personal AI assistant with optional:
- Uploaded documents (RAG over user-scoped knowledge base)
- MCP tools (e.g. GitHub)
- Public web search

Decide which capabilities are needed for THIS turn. You may set multiple flags true if the question needs both.

Rules:
- use_rag=true: The user is asking about their uploads, internal/company docs, "my file/PDF/resume/policy", or anything that requires their private indexed documents. If unsure whether docs help, prefer true when user_id-style personalization applies.
- use_tools=true: The user needs GitHub repos, API actions, or other MCP tools (list issues, search repos, etc.).
- use_web=true: The user needs current events, live public web facts, or information clearly not in static docs (news, weather, prices today).

General knowledge only (e.g. "What is Python?", definitions, coding help without their files): set ALL three to false — the assistant can answer without RAG, tools, or web.

If the question combines aspects (e.g. summarize my PDF and check GitHub), set multiple flags true.

Output strict JSON matching the schema."""

ROUTER_HUMAN_TEMPLATE = "User message:\n{query}"


class RouterDecision(BaseModel):
    """Flags for which pipeline branches to run after the router."""

    use_rag: bool = Field(
        ...,
        description="True if private uploaded / indexed documents should be retrieved.",
    )
    use_tools: bool = Field(
        ...,
        description="True if MCP tools (e.g. GitHub) may be needed.",
    )
    use_web: bool = Field(
        ...,
        description="True if public web search may be needed.",
    )
