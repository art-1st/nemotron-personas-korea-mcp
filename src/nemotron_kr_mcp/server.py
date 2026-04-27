"""MCP server wiring: register tools and run on stdio transport."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from nemotron_kr_mcp.cost_guard import BudgetExceededError
from nemotron_kr_mcp.dataset import Dataset
from nemotron_kr_mcp.tools.distribution import query_distribution
from nemotron_kr_mcp.tools.facets import dataset_summary, list_facet_values
from nemotron_kr_mcp.tools.sample import sample_personas
from nemotron_kr_mcp.tools.search import search_occupations

log = logging.getLogger("nemotron_kr_mcp")

TOOL_SPECS: list[Tool] = [
    Tool(
        name="dataset_summary",
        description=(
            "Return high-level metadata about the Nemotron-Personas-Korea dataset: "
            "row count, column list, groupable vs narrative columns, list of provinces, "
            "and the canonical age-group labels."
        ),
        inputSchema={"type": "object", "properties": {}, "additionalProperties": False},
    ),
    Tool(
        name="list_facet_values",
        description=(
            "List distinct values of a single categorical column "
            "(e.g. province, education_level). Refuses narrative columns."
        ),
        inputSchema={
            "type": "object",
            "required": ["column"],
            "properties": {
                "column": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 100},
            },
            "additionalProperties": False,
        },
    ),
    Tool(
        name="search_occupations",
        description=(
            "Search the free-text Korean `occupation` field by substring keywords (OR-combined). "
            "Returns matching occupation strings with counts so the caller can use exact strings "
            "in `query_distribution.filters.occupation`."
        ),
        inputSchema={
            "type": "object",
            "required": ["keywords"],
            "properties": {
                "keywords": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 50},
            },
            "additionalProperties": False,
        },
    ),
    Tool(
        name="query_distribution",
        description=(
            "Aggregate filtered personas by zero or more grouping columns. "
            "Supports filters (province/district/sex/age_min/age_max/age_groups/"
            "marital_status/education_level/bachelors_field/family_type/housing_type/"
            "occupation/occupation_contains). When grouped by a high-cardinality column "
            "(occupation, district, family_type), results are limited to top_n."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "filters": {"type": "object"},
                "group_by": {"type": "array", "items": {"type": "string"}},
                "metric": {"type": "string", "enum": ["count", "ratio"], "default": "count"},
                "top_n": {"type": "integer", "minimum": 1, "maximum": 200},
            },
            "additionalProperties": False,
        },
    ),
    Tool(
        name="sample_personas",
        description=(
            "Return up to 50 full persona records matching the given filters. "
            "Narrative persona text is excluded by default to save tokens — set "
            "include_narrative=true to include it (counts against the cost budget)."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "filters": {"type": "object"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 5},
                "include_narrative": {"type": "boolean", "default": False},
                "seed": {"type": "integer"},
            },
            "additionalProperties": False,
        },
    ),
]


def _make_handlers(ds: Dataset) -> dict[str, Callable[..., Any]]:
    """Return a plain dict of {tool_name: async_callable} for direct test access."""

    async def _dataset_summary(**kwargs: Any) -> list[TextContent]:
        try:
            result = dataset_summary(ds)
        except BudgetExceededError as e:
            return [TextContent(type="text", text=str(e))]
        except (ValueError, TypeError) as e:
            return [TextContent(type="text", text=f"오류: {e}")]
        return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False))]

    async def _list_facet_values(**kwargs: Any) -> list[TextContent]:
        try:
            result = list_facet_values(ds, **kwargs)
        except BudgetExceededError as e:
            return [TextContent(type="text", text=str(e))]
        except (ValueError, TypeError) as e:
            return [TextContent(type="text", text=f"오류: {e}")]
        return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False))]

    async def _search_occupations(**kwargs: Any) -> list[TextContent]:
        try:
            result = search_occupations(ds, **kwargs)
        except BudgetExceededError as e:
            return [TextContent(type="text", text=str(e))]
        except (ValueError, TypeError) as e:
            return [TextContent(type="text", text=f"오류: {e}")]
        return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False))]

    async def _query_distribution(**kwargs: Any) -> list[TextContent]:
        try:
            result = query_distribution(ds, **kwargs)
        except BudgetExceededError as e:
            return [TextContent(type="text", text=str(e))]
        except (ValueError, TypeError) as e:
            return [TextContent(type="text", text=f"오류: {e}")]
        return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False))]

    async def _sample_personas(**kwargs: Any) -> list[TextContent]:
        try:
            result = sample_personas(ds, **kwargs)
        except BudgetExceededError as e:
            return [TextContent(type="text", text=str(e))]
        except (ValueError, TypeError) as e:
            return [TextContent(type="text", text=f"오류: {e}")]
        return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False))]

    return {
        "dataset_summary": _dataset_summary,
        "list_facet_values": _list_facet_values,
        "search_occupations": _search_occupations,
        "query_distribution": _query_distribution,
        "sample_personas": _sample_personas,
    }


def build_server(
    dataset: Dataset | None = None,
    *,
    parquet_path: str | None = None,
) -> Server:
    """Wire all tools onto a Server instance and return it.

    Pass either a pre-built ``dataset`` (tests) or a ``parquet_path`` (CLI). If
    both are omitted, ``Dataset()`` falls back to ``$NEMOTRON_KR_PARQUET`` then
    the bundled ``./data/personas.parquet``.

    The returned Server has the standard MCP request_handlers populated so it
    can be handed directly to ``server.run(read, write, ...)``.  The handler
    functions are also stored on ``server._tool_handlers`` (a plain dict keyed
    by tool name) so integration tests can call them without going through the
    protocol envelope.
    """
    if dataset is not None and parquet_path is not None:
        raise ValueError("pass either `dataset` or `parquet_path`, not both")
    ds = dataset or Dataset(parquet_path=parquet_path)
    server = Server("nemotron-kr-mcp")

    handlers = _make_handlers(ds)
    # Expose for test access without the MCP protocol envelope.
    server._tool_handlers = handlers  # type: ignore[attr-defined]

    @server.list_tools()
    async def _list_tools() -> list[Tool]:
        return TOOL_SPECS

    @server.call_tool()
    async def _call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
        handler = handlers.get(name)
        if handler is None:
            return [TextContent(type="text", text=f"오류: unknown tool: {name!r}")]
        return await handler(**(arguments or {}))

    return server


def run(parquet_path: str | None = None) -> None:
    """Entry point: start the MCP stdio server with all tools registered."""
    logging.basicConfig(level=logging.INFO)
    server = build_server(parquet_path=parquet_path)
    if parquet_path:
        log.info("loaded parquet from --parquet: %s", parquet_path)

    async def _serve() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    asyncio.run(_serve())
