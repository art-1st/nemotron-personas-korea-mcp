"""Return a small, budget-checked sample of full persona records."""
from __future__ import annotations

from typing import Any

from nemotron_kr_mcp.cost_guard import CostBudget, DEFAULT_BUDGET, enforce_budget
from nemotron_kr_mcp.dataset import Dataset
from nemotron_kr_mcp.tools.distribution import _build_where
from nemotron_kr_mcp.tools.facets import NARRATIVE_COLUMNS

DEFAULT_LIMIT = 5
MAX_LIMIT = 50

STRUCTURED_COLUMNS = (
    "uuid", "sex", "age", "marital_status", "military_status",
    "family_type", "housing_type", "education_level", "bachelors_field",
    "occupation", "district", "province",
)


def sample_personas(
    ds: Dataset,
    filters: dict[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    include_narrative: bool = False,
    seed: int | None = None,
    budget: CostBudget = DEFAULT_BUDGET,
) -> dict[str, Any]:
    if limit < 1 or limit > MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_LIMIT}")

    where, params = _build_where(filters or {})
    cols = list(STRUCTURED_COLUMNS) + (sorted(NARRATIVE_COLUMNS) if include_narrative else [])
    col_sql = ", ".join(f'"{c}"' for c in cols)

    if seed is not None:
        # Deterministic ordering by hashing uuid with the seed
        sql = (
            f"SELECT {col_sql} FROM personas WHERE {where} "
            f"ORDER BY hash(uuid || '{seed}') LIMIT {limit}"
        )
    else:
        sql = (
            f"SELECT {col_sql} FROM (SELECT * FROM personas WHERE {where}) "
            f"USING SAMPLE {limit} ROWS"
        )

    rows = ds.query(sql, params)
    payload = {
        "count": len(rows),
        "limit_requested": limit,
        "include_narrative": include_narrative,
        "personas": rows,
    }
    enforce_budget(payload, budget=budget)
    return payload
