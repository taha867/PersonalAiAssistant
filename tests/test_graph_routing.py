"""Unit tests for router-based graph routing helpers."""
import pytest

from backend.graph_routing import (
    doc_answer_sufficient,
    route_after_reasoning_mcp,
    route_after_router,
    route_post_rag,
)


def test_route_after_router_prefers_retriever_when_use_rag():
    assert route_after_router({"router_use_rag": True}) == "retriever"
    assert route_after_router({"router_use_rag": False}) == "skip_retriever"


def test_route_post_rag_sourced_tools_first():
    st = {
        "sourced_pipeline": True,
        "request_use_tools": True,
        "router_use_rag": True,
        "router_use_tools": True,
        "router_use_web": True,
    }
    assert route_post_rag(st) == "reasoning_mcp"


def test_route_post_rag_sourced_web_when_no_tools():
    st = {
        "sourced_pipeline": True,
        "request_use_tools": True,
        "router_use_rag": False,
        "router_use_tools": False,
        "router_use_web": True,
    }
    assert route_post_rag(st) == "reasoning_web"


def test_route_post_rag_sourced_answer_when_all_false():
    st = {
        "sourced_pipeline": True,
        "request_use_tools": True,
        "router_use_rag": False,
        "router_use_tools": False,
        "router_use_web": False,
    }
    assert route_post_rag(st) == "answer"


def test_route_post_rag_caps_tools_when_request_disables():
    st = {
        "sourced_pipeline": True,
        "request_use_tools": False,
        "router_use_rag": False,
        "router_use_tools": True,
        "router_use_web": False,
    }
    assert route_post_rag(st) == "answer"


def test_route_post_rag_legacy_doc_sufficient_short_circuit():
    st = {
        "sourced_pipeline": False,
        "request_use_tools": True,
        "router_use_rag": True,
        "router_use_tools": False,
        "router_use_web": False,
        "retrieval_from_documents": True,
        "final_answer": "A detailed answer from docs.",
    }
    assert doc_answer_sufficient(st) is True
    assert route_post_rag(st) == "answer"


def test_route_after_reasoning_mcp_tool_pending():
    class _P:
        tool_calls = [{"id": "1"}]

    assert route_after_reasoning_mcp({"pending_ai_message": _P()}) == "tool"


def test_route_after_reasoning_mcp_to_web_or_answer():
    assert route_after_reasoning_mcp({"pending_ai_message": None, "router_use_web": True}) == "reasoning_web"
    assert route_after_reasoning_mcp({"pending_ai_message": None, "router_use_web": False}) == "answer"
