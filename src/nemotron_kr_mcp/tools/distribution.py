"""Filter + group_by aggregation tool over the personas table."""
from __future__ import annotations

from typing import Any

from nemotron_kr_mcp.cost_guard import CostBudget, DEFAULT_BUDGET, enforce_budget
from nemotron_kr_mcp.dataset import Dataset
from nemotron_kr_mcp.schema import (
    AGE_GROUPS,
    GROUPABLE_COLUMNS,
    HIGH_CARDINALITY_COLUMNS,
    age_group_sql_case,
)

DEFAULT_TOP_N = 20
MAX_TOP_N = 200

# Filter keys allowed on the public API. Mapping = how each lowers into SQL.
LIST_FILTER_COLUMNS: frozenset[str] = frozenset({
    "province", "district", "sex", "marital_status", "military_status",
    "education_level", "bachelors_field", "family_type", "housing_type",
    "occupation",
})
SPECIAL_FILTERS: frozenset[str] = frozenset({
    "age_min", "age_max", "age_groups", "occupation_contains",
})
ALLOWED_FILTERS = LIST_FILTER_COLUMNS | SPECIAL_FILTERS

ALLOWED_GROUP_BY: frozenset[str] = GROUPABLE_COLUMNS | {"age_group"}


def _build_where(filters: dict[str, Any]) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    for key, value in filters.items():
        if key not in ALLOWED_FILTERS:
            raise ValueError(f"unknown filter: {key!r}")
        if key in LIST_FILTER_COLUMNS:
            if not value:
                continue
            placeholders = ",".join(["?"] * len(value))
            clauses.append(f'"{key}" IN ({placeholders})')
            params.extend(value)
        elif key == "age_min":
            clauses.append("age >= ?")
            params.append(int(value))
        elif key == "age_max":
            clauses.append("age <= ?")
            params.append(int(value))
        elif key == "age_groups":
            ranges = [(lo, hi) for label, lo, hi in AGE_GROUPS if label in value]
            if not ranges:
                raise ValueError(f"unknown age_groups: {value}")
            or_clauses = " OR ".join(["age BETWEEN ? AND ?"] * len(ranges))
            clauses.append(f"({or_clauses})")
            for lo, hi in ranges:
                params.extend([lo, hi])
        elif key == "occupation_contains":
            if not value:
                continue
            or_clauses = " OR ".join(["occupation LIKE ?"] * len(value))
            clauses.append(f"({or_clauses})")
            params.extend(f"%{kw}%" for kw in value)
    where = " AND ".join(clauses) if clauses else "TRUE"
    return where, params


def query_distribution(
    ds: Dataset,
    filters: dict[str, Any] | None = None,
    group_by: list[str] | None = None,
    metric: str = "count",
    top_n: int | None = None,
    budget: CostBudget = DEFAULT_BUDGET,
) -> dict[str, Any]:
    filters = filters or {}
    group_by = group_by or []
    if metric not in ("count", "ratio"):
        raise ValueError(f"metric must be 'count' or 'ratio', got {metric!r}")
    for g in group_by:
        if g not in ALLOWED_GROUP_BY:
            raise ValueError(f"group_by column not allowed: {g!r}")
    if top_n is not None and (top_n < 1 or top_n > MAX_TOP_N):
        raise ValueError(f"top_n must be between 1 and {MAX_TOP_N}")

    effective_top_n = top_n or DEFAULT_TOP_N

    where, params = _build_where(filters)
    total_dataset = ds.row_count()
    total_filtered = ds.query(
        f"SELECT COUNT(*) AS c FROM personas WHERE {where}", params
    )[0]["c"]

    payload: dict[str, Any] = {
        "total_dataset": total_dataset,
        "total_filtered": total_filtered,
        "filters": filters,
        "group_by": group_by,
        "metric": metric,
        "groups": [],
    }

    # Convenience for "X 비율" style queries with no group_by:
    # also report the ratio against an unfiltered baseline matching every filter
    # except `occupation`/`occupation_contains` (so the LLM gets ratio of IT among
    # 경기 20-30대, not ratio of IT among everyone).
    if not group_by and ("occupation" in filters or "occupation_contains" in filters):
        baseline_filters = {
            k: v for k, v in filters.items()
            if k not in ("occupation", "occupation_contains")
        }
        b_where, b_params = _build_where(baseline_filters)
        baseline = ds.query(
            f"SELECT COUNT(*) AS c FROM personas WHERE {b_where}", b_params
        )[0]["c"]
        payload["total_in_baseline"] = baseline
        payload["ratio_of_baseline"] = (total_filtered / baseline) if baseline else 0.0

    if group_by:
        select_exprs = []
        for g in group_by:
            if g == "age_group":
                select_exprs.append(f"({age_group_sql_case('age')}) AS age_group")
            else:
                select_exprs.append(f'"{g}"')
        group_sql = ", ".join(select_exprs)
        order_by = "count DESC"
        sql = (
            f"SELECT {group_sql}, COUNT(*) AS count "
            f"FROM personas WHERE {where} "
            f"GROUP BY {', '.join(str(i + 1) for i in range(len(group_by)))} "
            f"ORDER BY {order_by} LIMIT {effective_top_n}"
        )
        rows = ds.query(sql, params)
        for r in rows:
            if metric == "ratio" and total_filtered:
                r["ratio"] = r["count"] / total_filtered
        payload["groups"] = rows
        payload["top_n"] = effective_top_n

    enforce_budget(payload, budget=budget)
    return payload
