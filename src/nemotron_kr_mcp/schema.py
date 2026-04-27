"""Static metadata about the dataset's categorical fields."""
from __future__ import annotations

PROVINCES: tuple[str, ...] = (
    "서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종",
    "경기", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주",
)

# (label, min_age_inclusive, max_age_inclusive)
AGE_GROUPS: tuple[tuple[str, int, int], ...] = (
    ("19대", 19, 19),  # dataset includes 19 as legal-adult floor
    ("20대", 20, 29),
    ("30대", 30, 39),
    ("40대", 40, 49),
    ("50대", 50, 59),
    ("60대", 60, 69),
    ("70대", 70, 79),
    ("80대", 80, 89),
    ("90대", 90, 99),
)

# Columns the LLM may group_by or filter on. Excludes free-text narrative fields.
GROUPABLE_COLUMNS: frozenset[str] = frozenset({
    "sex", "age", "marital_status", "military_status",
    "family_type", "housing_type", "education_level", "bachelors_field",
    "occupation", "district", "province",
})

# Subset that is high-cardinality — enforce top_n in distribution queries.
HIGH_CARDINALITY_COLUMNS: frozenset[str] = frozenset({
    "occupation", "district", "family_type",
})


def age_group_for(age: int) -> str | None:
    for label, lo, hi in AGE_GROUPS:
        if lo <= age <= hi:
            return label
    return None


def age_group_sql_case(age_expr: str = "age") -> str:
    """Return a DuckDB CASE expression mapping `age_expr` to an age-group label."""
    whens = "\n".join(
        f"    WHEN {age_expr} BETWEEN {lo} AND {hi} THEN '{label}'"
        for label, lo, hi in AGE_GROUPS
    )
    return f"CASE\n{whens}\n    ELSE NULL\nEND"
