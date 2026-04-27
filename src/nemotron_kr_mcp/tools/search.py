"""Substring-keyword search over the free-text `occupation` field."""
from __future__ import annotations

from typing import Any

from nemotron_kr_mcp.cost_guard import enforce_budget
from nemotron_kr_mcp.dataset import Dataset


def search_occupations(
    ds: Dataset,
    keywords: list[str],
    limit: int = 50,
) -> dict[str, Any]:
    if not keywords:
        raise ValueError("`keywords` must be a non-empty list")

    where_or = " OR ".join(["occupation LIKE ?" for _ in keywords])
    params = [f"%{kw}%" for kw in keywords]
    sql = (
        f"SELECT occupation, COUNT(*) AS count "
        f"FROM personas WHERE {where_or} "
        f"GROUP BY occupation ORDER BY count DESC, occupation ASC"
    )
    rows = ds.query(sql, params)
    truncated = len(rows) > limit
    payload = {
        "keywords": keywords,
        "total_matched_occupations": len(rows),
        "matches": rows[:limit],
        "truncated": truncated,
    }
    enforce_budget(payload)
    return payload
