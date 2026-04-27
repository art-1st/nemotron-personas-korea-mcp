"""Cheap, cacheable discovery tools."""
from __future__ import annotations

from typing import Any

from nemotron_kr_mcp.dataset import Dataset
from nemotron_kr_mcp.schema import AGE_GROUPS, GROUPABLE_COLUMNS, PROVINCES

NARRATIVE_COLUMNS: frozenset[str] = frozenset({
    "professional_persona", "sports_persona", "arts_persona", "travel_persona",
    "culinary_persona", "family_persona", "persona", "cultural_background",
    "skills_and_expertise", "skills_and_expertise_list",
    "hobbies_and_interests", "hobbies_and_interests_list",
    "career_goals_and_ambitions",
})


def dataset_summary(ds: Dataset) -> dict[str, Any]:
    return {
        "row_count": ds.row_count(),
        "column_count": len(ds.columns()),
        "columns": list(ds.columns()),
        "groupable_columns": sorted(GROUPABLE_COLUMNS),
        "narrative_columns": sorted(NARRATIVE_COLUMNS),
        "provinces": list(PROVINCES),
        "age_groups": [label for label, _, _ in AGE_GROUPS],
        "license": "CC BY 4.0 (NVIDIA Nemotron-Personas-Korea)",
    }


def list_facet_values(
    ds: Dataset,
    column: str,
    limit: int = 100,
) -> dict[str, Any]:
    if column not in ds.columns():
        raise ValueError(f"unknown column: {column!r}")
    if column in NARRATIVE_COLUMNS:
        raise ValueError(
            f"{column!r} is a free-text narrative column; "
            f"use search_occupations or sample_personas instead"
        )
    values = ds.distinct(column)
    truncated = len(values) > limit
    return {
        "column": column,
        "total_distinct": len(values),
        "values": values[:limit],
        "truncated": truncated,
    }
