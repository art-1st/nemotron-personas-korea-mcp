"""Integration tests for the MCP server wiring.

Approach: ``build_server`` stores the underlying async callables on
``server._tool_handlers`` (a ``{name: async_callable}`` dict).  Tests drive
the tools through that dict instead of through the protocol envelope, which
keeps the tests fast and readable while still exercising the actual dispatch
logic, error handling, and BudgetExceededError path.

We also verify that the MCP list_tools / call_tool handlers are properly
registered in ``server.request_handlers`` so the SDK can route real protocol
messages.
"""
from __future__ import annotations

import pytest

from mcp.server import Server
from mcp.types import (
    CallToolRequest,
    ListToolsRequest,
    TextContent,
)

from nemotron_kr_mcp.server import TOOL_SPECS, build_server


def test_build_server_accepts_parquet_path(fixture_parquet):
    server = build_server(parquet_path=str(fixture_parquet))
    # Sanity: the server bound to the fixture parquet should report 5 rows.
    import asyncio, json
    out = asyncio.run(server._tool_handlers["dataset_summary"]())
    assert json.loads(out[0].text)["row_count"] == 5


def test_build_server_rejects_both_dataset_and_parquet_path(fixture_dataset, fixture_parquet):
    with pytest.raises(ValueError, match="not both"):
        build_server(dataset=fixture_dataset, parquet_path=str(fixture_parquet))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _call(server: Server, name: str, **kwargs) -> list[TextContent]:
    """Invoke a tool through the registered _tool_handlers dict."""
    return await server._tool_handlers[name](**kwargs)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Tool registry tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_server_lists_expected_tools(fixture_dataset):
    server: Server = build_server(fixture_dataset)
    names = sorted(t.name for t in TOOL_SPECS)
    assert names == [
        "dataset_summary",
        "list_facet_values",
        "query_distribution",
        "sample_personas",
        "search_occupations",
    ]


@pytest.mark.asyncio
async def test_mcp_list_tools_handler_registered(fixture_dataset):
    """Verify that the MCP SDK list_tools request handler is wired up."""
    server = build_server(fixture_dataset)
    handler = server.request_handlers[ListToolsRequest]
    req = ListToolsRequest(method="tools/list")
    result = await handler(req)
    tool_names = sorted(t.name for t in result.root.tools)
    assert tool_names == sorted(t.name for t in TOOL_SPECS)


@pytest.mark.asyncio
async def test_mcp_call_tool_handler_registered(fixture_dataset):
    """Verify that the MCP SDK call_tool request handler is wired up."""
    server = build_server(fixture_dataset)
    assert CallToolRequest in server.request_handlers


# ---------------------------------------------------------------------------
# Tool invocation tests (via _tool_handlers)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_call_dataset_summary_tool(fixture_dataset):
    server = build_server(fixture_dataset)
    contents = await _call(server, "dataset_summary")
    assert isinstance(contents[0], TextContent)
    assert "row_count" in contents[0].text
    assert "5" in contents[0].text


@pytest.mark.asyncio
async def test_call_list_facet_values_tool(fixture_dataset):
    server = build_server(fixture_dataset)
    import json
    contents = await _call(server, "list_facet_values", column="province")
    data = json.loads(contents[0].text)
    # list_facet_values returns {"column": ..., "values": [...], ...}
    assert data["column"] == "province"
    provinces = data["values"]
    assert "경기" in provinces
    assert "서울" in provinces


@pytest.mark.asyncio
async def test_call_search_occupations_tool(fixture_dataset):
    server = build_server(fixture_dataset)
    import json
    contents = await _call(server, "search_occupations", keywords=["소프트웨어"])
    data = json.loads(contents[0].text)
    # search_occupations returns {"matches": [...], ...}
    assert data["total_matched_occupations"] >= 1
    assert any("소프트웨어" in row["occupation"] for row in data["matches"])


@pytest.mark.asyncio
async def test_call_query_distribution_tool(fixture_dataset):
    server = build_server(fixture_dataset)
    contents = await _call(
        server,
        "query_distribution",
        filters={
            "province": ["경기"],
            "age_min": 20,
            "age_max": 39,
            "occupation_contains": ["소프트웨어", "컴퓨터", "정보통신"],
        },
        metric="ratio",
    )
    text = contents[0].text
    assert "ratio_of_baseline" in text
    assert "1.0" in text  # both 경기 20–39 IT rows match the occupation_contains filter


@pytest.mark.asyncio
async def test_call_sample_personas_tool(fixture_dataset):
    server = build_server(fixture_dataset)
    import json
    contents = await _call(server, "sample_personas", limit=2)
    data = json.loads(contents[0].text)
    # sample_personas returns {"count": ..., "personas": [...], ...}
    assert isinstance(data, dict)
    assert "personas" in data
    assert data["count"] <= 2
    # Narrative columns should be absent by default
    if data["personas"]:
        assert "professional_persona" not in data["personas"][0]


@pytest.mark.asyncio
async def test_call_tool_returns_error_text_on_budget_exceeded(fixture_dataset):
    """BudgetExceededError must be caught and returned as TextContent, not raised.

    ``sample_personas`` uses ``budget=DEFAULT_BUDGET`` as a default parameter bound at
    import time, so patching ``cg.DEFAULT_BUDGET`` alone won't affect in-flight calls.
    Instead, patch the ``enforce_budget`` function in the ``sample`` module to always
    raise BudgetExceededError, which exercises the server's exception-handler path.
    """
    from unittest.mock import patch
    import nemotron_kr_mcp.cost_guard as cg

    tiny = cg.CostBudget(max_input_tokens=5)
    exc = cg.BudgetExceededError(estimated_tokens=99_999, budget=tiny)

    server = build_server(fixture_dataset)
    with patch("nemotron_kr_mcp.tools.sample.enforce_budget", side_effect=exc):
        contents = await _call(
            server,
            "sample_personas",
            limit=5,
            include_narrative=True,
        )
    text = contents[0].text
    assert "응답이 너무" in text or "too large" in text.lower() or "budget" in text.lower()


@pytest.mark.asyncio
async def test_call_tool_returns_error_text_on_unknown_tool(fixture_dataset):
    """Unknown tool name must return an error TextContent, not raise."""
    server = build_server(fixture_dataset)
    # Go through the registered MCP handler directly to test the dispatch path.
    handler = server.request_handlers[CallToolRequest]
    req = CallToolRequest(
        method="tools/call",
        params={"name": "nonexistent_tool", "arguments": {}},
    )
    result = await handler(req)
    content = result.root.content[0]
    assert isinstance(content, TextContent)
    assert "unknown tool" in content.text


@pytest.mark.asyncio
async def test_call_tool_returns_error_text_on_bad_args(fixture_dataset):
    """Bad arguments must return an error TextContent, not raise."""
    server = build_server(fixture_dataset)
    # list_facet_values requires `column`; passing nothing should give a TypeError/ValueError
    contents = await _call(server, "list_facet_values")
    assert "오류" in contents[0].text
