# Nemotron-Personas-Korea MCP Server Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expose the local `data/personas.parquet` (NVIDIA Nemotron-Personas-Korea, 111K-row sample) as an MCP server with cost guards, plus a Claude Code Skill so an LLM can answer Korean demographic questions like "경기도의 20–30대 IT직종 종사자 비율" without blowing token budgets.

**Architecture:** A stdio MCP server (`mcp` Python SDK) backed by an in-process **DuckDB** session that reads the parquet directly (no full load into RAM). Tools are deliberately narrow — the LLM composes them rather than expressing free-form SQL. A central `cost_guard` module estimates output bytes before serialization and rejects queries that would exceed configurable token budgets, with helpful messages telling the model how to narrow the request. A bundled Skill (`skill/nemotron-kr/SKILL.md`) teaches Claude Code when to invoke each tool and walks through the two example workflows.

**Tech Stack:**
- Python 3.13 + `uv` for project & venv management
- `mcp` (Anthropic Python SDK, stdio transport) + `pydantic` for tool schemas
- `duckdb` for parquet querying (no pandas/pyarrow required at runtime)
- `pytest` + `pytest-asyncio` for tests
- `tiktoken` (optional, fallback to byte/4 heuristic) for token estimation

---

## File Structure

```
nemotron-kr/
├── data/personas.parquet                 # already present (220 MB, 111,112 rows)
├── pyproject.toml                        # NEW — uv project, deps, console script
├── README.md                             # NEW — install + run + claude config
├── src/nemotron_kr_mcp/
│   ├── __init__.py                       # NEW — version
│   ├── __main__.py                       # NEW — `python -m nemotron_kr_mcp`
│   ├── server.py                         # NEW — MCP wiring & tool registration
│   ├── dataset.py                        # NEW — DuckDB connection singleton
│   ├── schema.py                         # NEW — provinces, age-group buckets, field metadata
│   ├── cost_guard.py                     # NEW — output size / token budget enforcement
│   └── tools/
│       ├── __init__.py                   # NEW
│       ├── facets.py                     # NEW — dataset_summary, list_facet_values
│       ├── distribution.py               # NEW — query_distribution
│       ├── sample.py                     # NEW — sample_personas
│       └── search.py                     # NEW — search_occupations
├── tests/
│   ├── conftest.py                       # NEW — tiny fixture parquet + fresh DuckDB
│   ├── test_dataset.py                   # NEW
│   ├── test_schema.py                    # NEW
│   ├── test_cost_guard.py                # NEW
│   ├── test_facets.py                    # NEW
│   ├── test_distribution.py              # NEW
│   ├── test_sample.py                    # NEW
│   ├── test_search.py                    # NEW
│   └── test_server_integration.py        # NEW — end-to-end via in-memory MCP
└── skill/nemotron-kr/SKILL.md            # NEW — Claude Code skill
```

**Decomposition rationale:** one file per tool keeps each module ~80 lines and isolates schema concerns. `cost_guard` is shared infrastructure used by every tool, so it lives at the package root. `dataset.py` owns the DuckDB connection so tests can swap in a fixture parquet via dependency injection.

---

## Task 1: Project scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `src/nemotron_kr_mcp/__init__.py`
- Create: `src/nemotron_kr_mcp/__main__.py`
- Create: `tests/conftest.py`
- Create: `.python-version`

- [ ] **Step 1: Pin Python version**

Create `.python-version`:

```
3.13
```

- [ ] **Step 2: Create `pyproject.toml`**

```toml
[project]
name = "nemotron-kr-mcp"
version = "0.1.0"
description = "MCP server over the Nemotron-Personas-Korea dataset with cost guards."
requires-python = ">=3.13"
dependencies = [
    "mcp>=1.2.0",
    "duckdb>=1.1.0",
    "pydantic>=2.7",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.3",
    "pytest-asyncio>=0.24",
]

[project.scripts]
nemotron-kr-mcp = "nemotron_kr_mcp.__main__:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/nemotron_kr_mcp"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

- [ ] **Step 3: Initialize the venv & install**

Run:

```bash
uv sync --extra dev
```

Expected: creates `.venv/`, installs mcp, duckdb, pydantic, pytest, pytest-asyncio. Exit 0.

- [ ] **Step 4: Create package skeleton**

Create `src/nemotron_kr_mcp/__init__.py`:

```python
__version__ = "0.1.0"
```

Create `src/nemotron_kr_mcp/__main__.py`:

```python
from nemotron_kr_mcp.server import run

def main() -> None:
    run()

if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Create a tiny fixture parquet for tests**

Create `tests/conftest.py`:

```python
from __future__ import annotations

import os
from pathlib import Path

import duckdb
import pytest

FIXTURE_ROWS = """
SELECT * FROM (VALUES
  ('u1','전문 프로 텍스트','sp','ar','tr','cu','fa','요약','문화','스킬','스킬리스트','취미','취미리스트','목표','남자',25,'미혼','비현역','1인가구','아파트','4년제 대학교','정보통신기술','응용 소프트웨어 개발자','경기-성남시 분당구','경기','대한민국'),
  ('u2','전문 프로 텍스트','sp','ar','tr','cu','fa','요약','문화','스킬','스킬리스트','취미','취미리스트','목표','여자',32,'배우자있음','비현역','부부','아파트','4년제 대학교','정보통신기술','컴퓨터시스템 설계 및 분석가','경기-수원시 영통구','경기','대한민국'),
  ('u3','전문 프로 텍스트','sp','ar','tr','cu','fa','요약','문화','스킬','스킬리스트','취미','취미리스트','목표','남자',45,'배우자있음','비현역','부부+자녀','아파트','고등학교','해당없음','음식점 주방장','경기-고양시 일산동구','경기','대한민국'),
  ('u4','전문 프로 텍스트','sp','ar','tr','cu','fa','요약','문화','스킬','스킬리스트','취미','취미리스트','목표','여자',28,'미혼','비현역','1인가구','오피스텔','4년제 대학교','경영·행정·법','마케팅 전문가','서울-강남구','서울','대한민국'),
  ('u5','전문 프로 텍스트','sp','ar','tr','cu','fa','요약','문화','스킬','스킬리스트','취미','취미리스트','목표','남자',62,'배우자있음','비현역','부부','단독주택','초등학교','해당없음','농업 종사자','전남-해남군','전남','대한민국')
) AS t(uuid,professional_persona,sports_persona,arts_persona,travel_persona,culinary_persona,family_persona,persona,cultural_background,skills_and_expertise,skills_and_expertise_list,hobbies_and_interests,hobbies_and_interests_list,career_goals_and_ambitions,sex,age,marital_status,military_status,family_type,housing_type,education_level,bachelors_field,occupation,district,province,country)
"""


@pytest.fixture(scope="session")
def fixture_parquet(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("data") / "personas.parquet"
    con = duckdb.connect()
    con.execute(f"COPY ({FIXTURE_ROWS}) TO '{out}' (FORMAT PARQUET)")
    con.close()
    return out


@pytest.fixture()
def fixture_dataset(fixture_parquet, monkeypatch):
    """Return a fresh Dataset bound to the fixture parquet."""
    from nemotron_kr_mcp.dataset import Dataset
    return Dataset(parquet_path=fixture_parquet)
```

- [ ] **Step 6: Verify scaffolding**

Run:

```bash
uv run python -c "import nemotron_kr_mcp; print(nemotron_kr_mcp.__version__)"
uv run pytest -q
```

Expected: prints `0.1.0`. Pytest reports `no tests ran` (exit 5). That's fine for now.

- [ ] **Step 7: Commit**

```bash
git init -q && git add . && git commit -q -m "feat: scaffold nemotron-kr-mcp project"
```

---

## Task 2: Dataset module (DuckDB-backed)

**Files:**
- Create: `src/nemotron_kr_mcp/dataset.py`
- Create: `tests/test_dataset.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_dataset.py`:

```python
from pathlib import Path

import pytest

from nemotron_kr_mcp.dataset import Dataset


def test_row_count(fixture_dataset):
    assert fixture_dataset.row_count() == 5


def test_column_names_match_expected(fixture_dataset):
    cols = fixture_dataset.columns()
    assert "province" in cols
    assert "occupation" in cols
    assert "age" in cols
    assert len(cols) == 26


def test_distinct_values_returns_sorted_strings(fixture_dataset):
    provinces = fixture_dataset.distinct("province")
    assert provinces == ["경기", "서울", "전남"]


def test_distinct_values_unknown_column_raises(fixture_dataset):
    with pytest.raises(ValueError, match="not a known column"):
        fixture_dataset.distinct("nope")


def test_query_returns_list_of_dicts(fixture_dataset):
    rows = fixture_dataset.query(
        "SELECT province, COUNT(*) AS n FROM personas GROUP BY 1 ORDER BY 1"
    )
    assert rows == [
        {"province": "경기", "n": 3},
        {"province": "서울", "n": 1},
        {"province": "전남", "n": 1},
    ]


def test_missing_parquet_raises_on_init(tmp_path):
    with pytest.raises(FileNotFoundError):
        Dataset(parquet_path=tmp_path / "missing.parquet")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_dataset.py -v`
Expected: import error / module not found.

- [ ] **Step 3: Implement `dataset.py`**

```python
"""DuckDB-backed accessor for the Nemotron-Personas-Korea parquet."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import duckdb

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "personas.parquet"


class Dataset:
    def __init__(self, parquet_path: Path | str | None = None) -> None:
        path = Path(parquet_path) if parquet_path else Path(
            os.environ.get("NEMOTRON_KR_PARQUET", DEFAULT_PATH)
        )
        if not path.exists():
            raise FileNotFoundError(f"parquet not found at {path}")
        self.path = path
        self._con = duckdb.connect()
        self._con.execute(
            "CREATE VIEW personas AS SELECT * FROM read_parquet(?)",
            [str(path)],
        )
        self._columns: tuple[str, ...] = tuple(
            r[0] for r in self._con.execute("DESCRIBE personas").fetchall()
        )

    def columns(self) -> tuple[str, ...]:
        return self._columns

    def row_count(self) -> int:
        return self._con.execute("SELECT COUNT(*) FROM personas").fetchone()[0]

    def distinct(self, column: str) -> list[str]:
        if column not in self._columns:
            raise ValueError(f"{column!r} is not a known column")
        rows = self._con.execute(
            f'SELECT DISTINCT "{column}" FROM personas WHERE "{column}" IS NOT NULL ORDER BY 1'
        ).fetchall()
        return [r[0] for r in rows]

    def query(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        cur = self._con.execute(sql, params or [])
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def close(self) -> None:
        self._con.close()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_dataset.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/nemotron_kr_mcp/dataset.py tests/test_dataset.py
git commit -m "feat(dataset): DuckDB accessor over parquet"
```

---

## Task 3: Schema metadata (provinces, age groups, field labels)

**Files:**
- Create: `src/nemotron_kr_mcp/schema.py`
- Create: `tests/test_schema.py`

This module hard-codes the **fixed** field-value catalog from the dataset card so the LLM can be told what filter values are valid without scanning the parquet.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_schema.py`:

```python
from nemotron_kr_mcp.schema import (
    AGE_GROUPS,
    GROUPABLE_COLUMNS,
    PROVINCES,
    age_group_for,
    age_group_sql_case,
)


def test_provinces_has_seventeen_entries():
    assert len(PROVINCES) == 17
    assert "경기" in PROVINCES
    assert "서울" in PROVINCES


def test_age_groups_cover_19_to_99():
    assert ("19대", 19, 19) in AGE_GROUPS
    assert ("20대", 20, 29) in AGE_GROUPS
    assert any(label.startswith("90") for label, _, _ in AGE_GROUPS)


def test_age_group_for_classifies_correctly():
    assert age_group_for(19) == "19대"
    assert age_group_for(20) == "20대"
    assert age_group_for(35) == "30대"
    assert age_group_for(99) == "90대"


def test_age_group_for_out_of_range_returns_none():
    assert age_group_for(5) is None
    assert age_group_for(150) is None


def test_age_group_sql_case_returns_valid_sql_fragment():
    sql = age_group_sql_case("age")
    assert "CASE" in sql
    assert "20대" in sql
    assert "30대" in sql


def test_groupable_columns_subset_of_schema():
    assert "province" in GROUPABLE_COLUMNS
    assert "occupation" in GROUPABLE_COLUMNS
    assert "professional_persona" not in GROUPABLE_COLUMNS  # narrative, not categorical
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_schema.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `schema.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_schema.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/nemotron_kr_mcp/schema.py tests/test_schema.py
git commit -m "feat(schema): static catalog for provinces, age groups, groupable columns"
```

---

## Task 4: Cost guard (output budget enforcement)

**Files:**
- Create: `src/nemotron_kr_mcp/cost_guard.py`
- Create: `tests/test_cost_guard.py`

The guard converts a planned response payload into an estimated **input-token cost** to the calling LLM and rejects payloads above a configurable cap. We use a deliberately conservative chars-per-token heuristic (3.0 for Korean-heavy JSON) and pricing tuned to Claude Opus (~$15/M input, ~$75/M output). Default cap: **$1.00 per response** — well under the user's $5 ceiling and leaves headroom for follow-up turns.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_cost_guard.py`:

```python
import pytest

from nemotron_kr_mcp.cost_guard import (
    BudgetExceededError,
    CostBudget,
    estimate_tokens,
    enforce_budget,
)


def test_estimate_tokens_korean_heavy_payload():
    # 60 Korean chars / 3.0 cpt ≈ 20 tokens
    payload = {"text": "가나다" * 20}
    tokens = estimate_tokens(payload)
    assert 15 <= tokens <= 35


def test_default_budget_allows_small_payload():
    enforce_budget({"hello": "world"})  # does not raise


def test_default_budget_rejects_oversize_payload():
    huge = {"rows": ["가나다" * 200] * 1000}  # ~ 200K Korean chars → ~66K tokens
    with pytest.raises(BudgetExceededError) as exc:
        enforce_budget(huge)
    msg = str(exc.value)
    assert "추정 토큰" in msg or "tokens" in msg
    assert "narrow" in msg.lower() or "필터" in msg


def test_custom_budget_accepts_small_payload_under_limit():
    enforce_budget({"x": "a" * 100}, budget=CostBudget(max_input_tokens=1000))


def test_custom_budget_rejects_when_over_limit():
    with pytest.raises(BudgetExceededError):
        enforce_budget(
            {"x": "a" * 100_000},
            budget=CostBudget(max_input_tokens=1000),
        )


def test_budget_from_dollar_cap_uses_opus_input_pricing():
    b = CostBudget.from_dollar_cap(0.15)  # $0.15 / ($15/M) = 10K tokens
    assert 9_000 <= b.max_input_tokens <= 11_000
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_cost_guard.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `cost_guard.py`**

```python
"""Estimate response size in LLM tokens and reject oversize payloads."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

# Conservative heuristic for Korean + JSON braces. Real value for Claude tokenizer
# on mixed Korean/JSON text is ~2.8–3.2 chars/token; we round to 3.0.
CHARS_PER_TOKEN = 3.0

# Claude Opus 4.7 input price (USD per million tokens), as published April 2026.
USD_PER_MILLION_INPUT_TOKENS = 15.0


@dataclass(frozen=True)
class CostBudget:
    max_input_tokens: int = 60_000  # ≈ $0.90 of Opus input cost per response
    hard_dollar_ceiling: float = 5.0  # informational; guard always enforces tokens

    @classmethod
    def from_dollar_cap(cls, dollars: float) -> "CostBudget":
        tokens = int(dollars / USD_PER_MILLION_INPUT_TOKENS * 1_000_000)
        return cls(max_input_tokens=tokens, hard_dollar_ceiling=dollars)


DEFAULT_BUDGET = CostBudget()


class BudgetExceededError(RuntimeError):
    """Raised when a planned response is too large to safely return."""

    def __init__(self, estimated_tokens: int, budget: CostBudget) -> None:
        approx_dollars = estimated_tokens * USD_PER_MILLION_INPUT_TOKENS / 1_000_000
        super().__init__(
            f"응답이 너무 큽니다: 추정 토큰 {estimated_tokens:,} (≈ ${approx_dollars:.2f}), "
            f"허용 한도 {budget.max_input_tokens:,} 토큰. "
            f"Please narrow the query: add filters (province, age range, sex), "
            f"reduce `limit`, or set `top_n` on group_by."
        )
        self.estimated_tokens = estimated_tokens
        self.budget = budget


def estimate_tokens(payload: Any) -> int:
    """Estimate tokens by serializing then dividing by chars-per-token heuristic."""
    serialized = json.dumps(payload, ensure_ascii=False)
    return int(len(serialized) / CHARS_PER_TOKEN)


def enforce_budget(payload: Any, budget: CostBudget = DEFAULT_BUDGET) -> int:
    """Estimate token cost of payload; raise BudgetExceededError if over budget.

    Returns the estimated token count for caller logging.
    """
    tokens = estimate_tokens(payload)
    if tokens > budget.max_input_tokens:
        raise BudgetExceededError(tokens, budget)
    return tokens
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_cost_guard.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/nemotron_kr_mcp/cost_guard.py tests/test_cost_guard.py
git commit -m "feat(cost-guard): token-budget enforcement with Korean-aware heuristic"
```

---

## Task 5: `dataset_summary` and `list_facet_values` tools

**Files:**
- Create: `src/nemotron_kr_mcp/tools/__init__.py`
- Create: `src/nemotron_kr_mcp/tools/facets.py`
- Create: `tests/test_facets.py`

These are the cheapest, most-cacheable tools. The LLM uses them to discover what filter values exist before composing distribution queries.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_facets.py`:

```python
import pytest

from nemotron_kr_mcp.tools.facets import dataset_summary, list_facet_values


def test_dataset_summary_returns_schema_and_counts(fixture_dataset):
    out = dataset_summary(fixture_dataset)
    assert out["row_count"] == 5
    assert out["column_count"] == 26
    assert "province" in out["groupable_columns"]
    assert "professional_persona" in out["narrative_columns"]
    assert out["age_groups"] == [
        "19대", "20대", "30대", "40대", "50대",
        "60대", "70대", "80대", "90대",
    ]
    assert "경기" in out["provinces"]


def test_list_facet_values_returns_distinct_sorted(fixture_dataset):
    out = list_facet_values(fixture_dataset, column="province")
    assert out["column"] == "province"
    assert out["values"] == ["경기", "서울", "전남"]
    assert out["truncated"] is False


def test_list_facet_values_truncates_high_cardinality(fixture_dataset):
    out = list_facet_values(fixture_dataset, column="occupation", limit=2)
    assert len(out["values"]) == 2
    assert out["truncated"] is True


def test_list_facet_values_rejects_narrative_column(fixture_dataset):
    with pytest.raises(ValueError, match="narrative"):
        list_facet_values(fixture_dataset, column="professional_persona")


def test_list_facet_values_rejects_unknown_column(fixture_dataset):
    with pytest.raises(ValueError, match="unknown"):
        list_facet_values(fixture_dataset, column="nope")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_facets.py -v`
Expected: ImportError.

- [ ] **Step 3: Create empty package marker**

Create `src/nemotron_kr_mcp/tools/__init__.py`:

```python
```

(Empty file — just a package marker.)

- [ ] **Step 4: Implement `tools/facets.py`**

```python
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_facets.py -v`
Expected: 5 passed.

- [ ] **Step 6: Commit**

```bash
git add src/nemotron_kr_mcp/tools/__init__.py src/nemotron_kr_mcp/tools/facets.py tests/test_facets.py
git commit -m "feat(tools): dataset_summary and list_facet_values"
```

---

## Task 6: `search_occupations` tool (substring match for free-text occupation)

**Files:**
- Create: `src/nemotron_kr_mcp/tools/search.py`
- Create: `tests/test_search.py`

Korean occupation strings are open-ended (e.g., "응용 소프트웨어 개발자"), so the LLM cannot enumerate IT jobs from a static list. This tool returns matching occupation strings + counts so the LLM can plug exact strings into `query_distribution`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_search.py`:

```python
import pytest

from nemotron_kr_mcp.tools.search import search_occupations


def test_keyword_substring_match(fixture_dataset):
    out = search_occupations(fixture_dataset, keywords=["소프트웨어"])
    assert out["matches"] == [
        {"occupation": "응용 소프트웨어 개발자", "count": 1},
    ]


def test_multiple_keywords_are_or_combined(fixture_dataset):
    out = search_occupations(fixture_dataset, keywords=["소프트웨어", "컴퓨터"])
    occs = sorted(m["occupation"] for m in out["matches"])
    assert occs == ["응용 소프트웨어 개발자", "컴퓨터시스템 설계 및 분석가"]


def test_results_sorted_by_count_desc(fixture_dataset):
    out = search_occupations(fixture_dataset, keywords=["전문", "주방", "농업"])
    counts = [m["count"] for m in out["matches"]]
    assert counts == sorted(counts, reverse=True)


def test_empty_keywords_raises(fixture_dataset):
    with pytest.raises(ValueError, match="keywords"):
        search_occupations(fixture_dataset, keywords=[])


def test_limit_caps_results(fixture_dataset):
    out = search_occupations(fixture_dataset, keywords=["전문", "주방", "농업", "마케팅"], limit=2)
    assert len(out["matches"]) == 2
    assert out["truncated"] is True
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_search.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `tools/search.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_search.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/nemotron_kr_mcp/tools/search.py tests/test_search.py
git commit -m "feat(tools): search_occupations with substring keyword OR"
```

---

## Task 7: `query_distribution` tool (filter + group_by + ratio/count)

**Files:**
- Create: `src/nemotron_kr_mcp/tools/distribution.py`
- Create: `tests/test_distribution.py`

This is the workhorse tool. It accepts:
- **filters:** `province`, `district`, `sex`, `age_min`, `age_max`, `age_groups`, `marital_status`, `education_level`, `bachelors_field`, `family_type`, `housing_type`, `occupation` (exact list), `occupation_contains` (keyword OR substring).
- **group_by:** zero or more of `GROUPABLE_COLUMNS` plus the synthetic `age_group`.
- **metric:** `"count"` or `"ratio"`. `"ratio"` returns `count_in_group / total_filtered`.
- **top_n:** required when grouping by a `HIGH_CARDINALITY_COLUMNS` field; default 20, max 200.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_distribution.py`:

```python
import pytest

from nemotron_kr_mcp.cost_guard import BudgetExceededError, CostBudget
from nemotron_kr_mcp.tools.distribution import query_distribution


def test_simple_count_no_groupby_returns_total(fixture_dataset):
    out = query_distribution(fixture_dataset, filters={"province": ["경기"]})
    assert out["total_filtered"] == 3
    assert out["total_dataset"] == 5
    assert out["groups"] == []


def test_groupby_age_group_with_ratio(fixture_dataset):
    out = query_distribution(
        fixture_dataset,
        filters={"province": ["경기"]},
        group_by=["age_group"],
        metric="ratio",
    )
    by_group = {g["age_group"]: g for g in out["groups"]}
    assert set(by_group) == {"20대", "30대", "40대"}
    assert by_group["20대"]["count"] == 1
    assert by_group["20대"]["ratio"] == pytest.approx(1 / 3)


def test_filter_by_age_range(fixture_dataset):
    out = query_distribution(
        fixture_dataset,
        filters={"age_min": 20, "age_max": 39},
    )
    assert out["total_filtered"] == 3  # u1(25), u2(32), u4(28)


def test_filter_occupation_contains_combines_with_other_filters(fixture_dataset):
    out = query_distribution(
        fixture_dataset,
        filters={
            "province": ["경기"],
            "age_min": 20, "age_max": 39,
            "occupation_contains": ["소프트웨어", "컴퓨터", "정보통신"],
        },
        metric="ratio",
    )
    # 경기 20-30대 = u1(25) + u2(32) + u3 excluded(45) → baseline 2
    # of those, both u1 & u2 are IT-ish → ratio 1.0
    assert out["total_filtered"] == 2
    assert out["total_in_baseline"] == 2
    assert out["ratio_of_baseline"] == pytest.approx(1.0)


def test_groupby_high_cardinality_requires_top_n(fixture_dataset):
    out = query_distribution(
        fixture_dataset,
        group_by=["occupation"],
        top_n=3,
    )
    assert len(out["groups"]) <= 3
    assert all("count" in g for g in out["groups"])


def test_groupby_high_cardinality_without_top_n_uses_default(fixture_dataset):
    out = query_distribution(fixture_dataset, group_by=["occupation"])
    # default top_n = 20, but only 5 rows → all 5 returned
    assert len(out["groups"]) == 5


def test_top_n_above_max_is_rejected(fixture_dataset):
    with pytest.raises(ValueError, match="top_n"):
        query_distribution(fixture_dataset, group_by=["occupation"], top_n=10_000)


def test_unknown_filter_column_is_rejected(fixture_dataset):
    with pytest.raises(ValueError, match="filter"):
        query_distribution(fixture_dataset, filters={"foo": ["bar"]})


def test_unknown_groupby_column_is_rejected(fixture_dataset):
    with pytest.raises(ValueError, match="group_by"):
        query_distribution(fixture_dataset, group_by=["nope"])


def test_oversize_response_is_rejected(fixture_dataset):
    tiny_budget = CostBudget(max_input_tokens=10)
    with pytest.raises(BudgetExceededError):
        query_distribution(
            fixture_dataset,
            group_by=["occupation"],
            top_n=200,
            budget=tiny_budget,
        )


def test_age_groups_filter_accepts_label_list(fixture_dataset):
    out = query_distribution(
        fixture_dataset,
        filters={"age_groups": ["20대", "30대"]},
    )
    assert out["total_filtered"] == 3
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_distribution.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `tools/distribution.py`**

```python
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
    if any(g in HIGH_CARDINALITY_COLUMNS for g in group_by) and top_n is None:
        effective_top_n = DEFAULT_TOP_N  # explicit comment: high-card defaults to 20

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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_distribution.py -v`
Expected: 11 passed.

- [ ] **Step 5: Commit**

```bash
git add src/nemotron_kr_mcp/tools/distribution.py tests/test_distribution.py
git commit -m "feat(tools): query_distribution with filters, group_by, ratio metric"
```

---

## Task 8: `sample_personas` tool

**Files:**
- Create: `src/nemotron_kr_mcp/tools/sample.py`
- Create: `tests/test_sample.py`

Returns full persona records for qualitative inspection. Hard-capped at 20 records by default and 50 max — each record can run ~2K Korean chars across 7 narrative fields.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_sample.py`:

```python
import pytest

from nemotron_kr_mcp.cost_guard import BudgetExceededError, CostBudget
from nemotron_kr_mcp.tools.sample import sample_personas


def test_default_sample_returns_records(fixture_dataset):
    out = sample_personas(fixture_dataset, filters={"province": ["경기"]})
    assert out["count"] == 3
    assert all("uuid" in p for p in out["personas"])
    # narrative fields are hidden by default to save tokens
    assert "professional_persona" not in out["personas"][0]


def test_include_narrative_fields(fixture_dataset):
    out = sample_personas(
        fixture_dataset,
        filters={"province": ["경기"]},
        include_narrative=True,
        limit=2,
    )
    assert all("professional_persona" in p for p in out["personas"])


def test_limit_max_enforced(fixture_dataset):
    with pytest.raises(ValueError, match="limit"):
        sample_personas(fixture_dataset, limit=1000)


def test_seed_makes_sampling_deterministic(fixture_dataset):
    a = sample_personas(fixture_dataset, limit=3, seed=42)
    b = sample_personas(fixture_dataset, limit=3, seed=42)
    assert [p["uuid"] for p in a["personas"]] == [p["uuid"] for p in b["personas"]]


def test_oversize_payload_rejected(fixture_dataset):
    tiny = CostBudget(max_input_tokens=5)
    with pytest.raises(BudgetExceededError):
        sample_personas(fixture_dataset, limit=5, include_narrative=True, budget=tiny)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_sample.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `tools/sample.py`**

```python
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

    order_clause = f"ORDER BY hash(uuid || '{seed}')" if seed is not None else "USING SAMPLE"
    if seed is not None:
        sql = f"SELECT {col_sql} FROM personas WHERE {where} {order_clause} LIMIT {limit}"
    else:
        sql = (
            f"SELECT {col_sql} FROM personas WHERE {where} "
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_sample.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/nemotron_kr_mcp/tools/sample.py tests/test_sample.py
git commit -m "feat(tools): sample_personas with narrative-field opt-in"
```

---

## Task 9: MCP server wiring

**Files:**
- Create: `src/nemotron_kr_mcp/server.py`
- Create: `tests/test_server_integration.py`

Register all four tools on a `mcp.server.Server` and run with the stdio transport. Pydantic models on each tool double as JSON-schema for the MCP capability advertisement.

- [ ] **Step 1: Write the failing test**

Create `tests/test_server_integration.py`:

```python
import pytest

from mcp.server import Server
from mcp.types import TextContent

from nemotron_kr_mcp.server import build_server


@pytest.mark.asyncio
async def test_server_lists_expected_tools(fixture_dataset):
    server: Server = build_server(fixture_dataset)
    handler = server.request_handlers
    # `list_tools` is a public capability; check via the registered handler
    tools = await server._tool_handlers["list_tools"]() if hasattr(server, "_tool_handlers") else None
    # mcp SDK exposes registered tools via `server.list_tools` decorator —
    # easier path: inspect the `tools` registry kept by the helper.
    names = sorted(t.name for t in await server.list_tools())
    assert names == [
        "dataset_summary",
        "list_facet_values",
        "query_distribution",
        "sample_personas",
        "search_occupations",
    ]


@pytest.mark.asyncio
async def test_call_dataset_summary_tool(fixture_dataset):
    server = build_server(fixture_dataset)
    result = await server.call_tool("dataset_summary", arguments={})
    assert isinstance(result[0], TextContent)
    assert "row_count" in result[0].text
    assert "5" in result[0].text


@pytest.mark.asyncio
async def test_call_query_distribution_tool(fixture_dataset):
    server = build_server(fixture_dataset)
    result = await server.call_tool(
        "query_distribution",
        arguments={
            "filters": {
                "province": ["경기"],
                "age_min": 20, "age_max": 39,
                "occupation_contains": ["소프트웨어", "컴퓨터", "정보통신"],
            },
            "metric": "ratio",
        },
    )
    text = result[0].text
    assert "ratio_of_baseline" in text
    assert "1.0" in text  # both 경기 20-30대 are IT in fixture


@pytest.mark.asyncio
async def test_call_tool_returns_error_text_on_budget_exceeded(fixture_dataset):
    server = build_server(fixture_dataset)
    # narrative=True + max limit normally fits, so we monkey-patch the budget tighter:
    import nemotron_kr_mcp.cost_guard as cg
    original = cg.DEFAULT_BUDGET
    cg.DEFAULT_BUDGET = cg.CostBudget(max_input_tokens=5)
    try:
        result = await server.call_tool(
            "sample_personas",
            arguments={"limit": 5, "include_narrative": True},
        )
        assert "응답이 너무 큽니다" in result[0].text or "too large" in result[0].text.lower()
    finally:
        cg.DEFAULT_BUDGET = original
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_server_integration.py -v`
Expected: ImportError on `nemotron_kr_mcp.server`.

- [ ] **Step 3: Implement `server.py`**

```python
"""MCP server wiring: register tools and run on stdio transport."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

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


def build_server(dataset: Dataset | None = None) -> Server:
    ds = dataset or Dataset()
    server = Server("nemotron-kr-mcp")

    @server.list_tools()
    async def _list_tools() -> list[Tool]:
        return TOOL_SPECS

    @server.call_tool()
    async def _call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
        try:
            if name == "dataset_summary":
                result = dataset_summary(ds)
            elif name == "list_facet_values":
                result = list_facet_values(ds, **arguments)
            elif name == "search_occupations":
                result = search_occupations(ds, **arguments)
            elif name == "query_distribution":
                result = query_distribution(ds, **arguments)
            elif name == "sample_personas":
                result = sample_personas(ds, **arguments)
            else:
                raise ValueError(f"unknown tool: {name!r}")
        except BudgetExceededError as e:
            return [TextContent(type="text", text=str(e))]
        except (ValueError, TypeError) as e:
            return [TextContent(type="text", text=f"오류: {e}")]
        return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False))]

    return server


def run() -> None:
    logging.basicConfig(level=logging.INFO)
    server = build_server()

    async def _serve() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    asyncio.run(_serve())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_server_integration.py -v`
Expected: 4 passed. (If the first test's reflection path differs by mcp SDK version, replace with: `assert {t.name for t in TOOL_SPECS} == {...}` — but try the registered path first.)

- [ ] **Step 5: Smoke-test the real server against the actual parquet**

Run:

```bash
uv run python -c "
import asyncio, json
from nemotron_kr_mcp.server import build_server
async def main():
    s = build_server()
    out = await s.call_tool('dataset_summary', arguments={})
    print(out[0].text[:200])
asyncio.run(main())
"
```

Expected: prints JSON containing `\"row_count\": 111112`.

- [ ] **Step 6: Commit**

```bash
git add src/nemotron_kr_mcp/server.py tests/test_server_integration.py
git commit -m "feat(server): wire up MCP stdio server with five tools"
```

---

## Task 10: Claude Code Skill

**Files:**
- Create: `skill/nemotron-kr/SKILL.md`

The Skill teaches Claude Code when to call which tool, walks through the two example workflows verbatim, and reminds the model that the cost guard will reject reckless queries.

- [ ] **Step 1: Author the skill**

Create `skill/nemotron-kr/SKILL.md`:

````markdown
---
name: nemotron-kr
description: 한국인 인구통계학적·지리적 분포 기반 합성 페르소나 데이터셋(Nemotron-Personas-Korea) 조회. 사용자가 한국의 직종/연령/지역 비율, 페르소나 샘플, 인구학적 분포를 묻거나 "경기도 20대", "30대 직종 분포", "서울 미혼" 같은 표현이 나오면 사용. nemotron-kr-mcp MCP 서버가 등록되어 있어야 함.
---

# Nemotron-Personas-Korea 사용 가이드

이 skill은 `nemotron-kr-mcp` MCP 서버를 통해 NVIDIA Nemotron-Personas-Korea 데이터셋(111,112명 합성 페르소나)을 조회한다. 모든 도구는 **응답 토큰 예산 가드**가 걸려 있으므로 너무 넓은 쿼리는 거부되고 좁히라는 안내가 돌아온다.

## 사용 가능한 도구

| 도구 | 용도 |
|---|---|
| `dataset_summary` | 컬럼 목록, 시도 17개, 연령대 라벨 등 메타데이터 |
| `list_facet_values` | 한 컬럼의 고유값 목록 (`province`, `education_level` 등) |
| `search_occupations` | 자유 텍스트 직종을 키워드로 부분일치 검색 |
| `query_distribution` | 필터 + group_by 집계, count 또는 ratio |
| `sample_personas` | 필터 조건의 페르소나를 1~50명 샘플 (서사 필드 옵션) |

## 핵심 규칙

1. **분류가 자유텍스트인 컬럼(occupation, district, family_type)은 group_by 시 항상 top_n이 적용됨** (기본 20). 결과가 잘리면 `top_n`을 명시해서 다시 호출.
2. **IT 직종처럼 카테고리 매핑이 필요한 경우**: 먼저 `search_occupations(keywords=[...])`로 매칭되는 직종 문자열 목록과 카운트를 확인한 뒤, `query_distribution`의 `filters.occupation_contains`(키워드) 또는 `filters.occupation`(정확 일치 리스트)에 넘긴다.
3. **연령대 표현**: `age_min`/`age_max` 정수 범위 또는 `age_groups: ["20대","30대"]` 라벨 리스트.
4. **비율 질문에는 `metric: "ratio"`**. 직종 필터가 있고 group_by가 없으면 응답에 `ratio_of_baseline`(직종 필터를 뺀 동일 인구 대비 비율)이 자동으로 포함된다.
5. **예산 초과 오류**가 돌아오면 사과 대신 즉시 필터를 좁히거나 `top_n`/`limit`을 줄여 재시도.

## 예시 1: "경기도의 20-30대 IT직종 종사자 비율 알려줘"

```
1) search_occupations(keywords=["소프트웨어","컴퓨터","정보통신","개발자","프로그래머","웹","데이터","네트워크","보안"])
   → IT로 분류할 직종 문자열을 확인하고 합계가 합리적인지 점검.

2) query_distribution(
     filters={
       "province": ["경기"],
       "age_min": 20, "age_max": 39,
       "occupation_contains": ["소프트웨어","컴퓨터","정보통신","개발자","프로그래머","웹","데이터","네트워크","보안"]
     },
     metric="ratio"
   )
   → 응답의 `total_filtered`(IT 인원), `total_in_baseline`(경기 20-30대 전체), `ratio_of_baseline`(비율)을 사용자에게 그대로 보고.
```

핵심: **두 번 부른다.** 1단계 없이 키워드를 추측하면 누락이 생긴다.

## 예시 2: "연령대별 직종 분포 정리해줘"

```
1) query_distribution(
     group_by=["age_group", "occupation"],
     top_n=5,
     metric="ratio"
   )
   → 각 연령대 안에서 상위 5개 직종 + 그 연령대 내 비율.
```

해석 시 주의: `metric="ratio"`이고 group_by가 두 컬럼인 경우, 비율 분모는 **필터 후 전체 인원**이다. "20대 안에서의 비율"을 원하면 연령대별로 따로 호출해야 한다 — 사용자가 후자를 원하면 `age_groups=["20대"]` 등으로 9번 호출.

## 흔한 실수와 회피

- ❌ `group_by=["occupation"]`를 `top_n` 없이 호출 → 결과가 기본 20개로 잘려서 "전체 직종 분포"라고 답하지 말 것. 응답의 `top_n`과 `total_filtered`를 항상 확인하고 사용자에게 명시.
- ❌ `sample_personas(limit=50, include_narrative=true)`를 무필터로 호출 → 토큰 예산을 초과해 거부됨. 항상 `filters`를 먼저 좁힐 것.
- ❌ 페르소나 텍스트의 일부분을 인용해 통계처럼 일반화하지 말 것. 통계는 `query_distribution`만 사용.

## 라이선스 표기

데이터셋 인용 시 "NVIDIA Nemotron-Personas-Korea (CC BY 4.0)"를 한 번이라도 명시.
````

- [ ] **Step 2: Commit**

```bash
git add skill/nemotron-kr/SKILL.md
git commit -m "feat(skill): add nemotron-kr Claude Code skill"
```

---

## Task 11: README + Claude Code MCP wiring instructions

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write the README**

Create `README.md`:

````markdown
# nemotron-kr-mcp

An MCP server over the [NVIDIA Nemotron-Personas-Korea](https://huggingface.co/datasets/nvidia/Nemotron-Personas-Korea) synthetic persona dataset (CC BY 4.0). Lets an LLM ask demographic questions about a 111K-row Korean persona corpus without blowing token budgets.

## Install

```bash
uv sync --extra dev
uv run pytest -q
```

The dataset parquet is expected at `./data/personas.parquet` (220 MB). Override with `NEMOTRON_KR_PARQUET=/abs/path.parquet`.

## Run

```bash
uv run nemotron-kr-mcp
```

Speaks MCP over stdio.

## Wire into Claude Code

Add to `~/.claude/settings.json` (or project `.claude/settings.json`):

```json
{
  "mcpServers": {
    "nemotron-kr": {
      "command": "uv",
      "args": ["--directory", "/Users/yoonhwan/dev/datasets/nemotron-kr", "run", "nemotron-kr-mcp"]
    }
  }
}
```

Install the bundled skill so Claude Code knows when to invoke the server:

```bash
mkdir -p ~/.claude/skills
ln -s "$(pwd)/skill/nemotron-kr" ~/.claude/skills/nemotron-kr
```

## Tools

| Tool | Purpose |
|---|---|
| `dataset_summary` | Schema, row count, province list, age-group labels |
| `list_facet_values` | Distinct values of a categorical column |
| `search_occupations` | Substring search over the Korean `occupation` field |
| `query_distribution` | Filter + group_by + count/ratio |
| `sample_personas` | Up to 50 records, narrative fields opt-in |

## Cost guard

Every tool runs the planned response through `cost_guard.enforce_budget` before returning. Default cap = 60K input tokens (~$0.90 of Claude Opus input cost), well under the configured $5 hard ceiling. Oversize requests fail with a Korean-language error telling the model how to narrow.

Override per-call by passing `budget=CostBudget(...)` from Python; not exposed via MCP to keep the LLM from disabling its own seatbelt.

## License

Code: MIT. Dataset: CC BY 4.0 © NVIDIA.
````

- [ ] **Step 2: Final full-suite verification**

Run:

```bash
uv run pytest -v
```

Expected: All tests pass (≈ 35 tests across 7 files).

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: add README with install, run, claude code wiring"
```

---

## Self-Review Notes

**Spec coverage:**
- ✅ Python 3 — pinned to 3.13 in `.python-version` and `pyproject.toml`.
- ✅ MCP server — Task 9, stdio transport.
- ✅ Claude Code Skill with the two example queries — Task 10, both examples written out as numbered steps.
- ✅ Example "경기도 20-30대 IT 비율" — supported via `occupation_contains` + `ratio_of_baseline` (Task 7); skill walks through it.
- ✅ Example "연령대별 직종 분포" — supported via `group_by=["age_group","occupation"]` with `top_n` (Task 7); skill walks through it.
- ✅ Detect/refuse oversized requests with a $5 ceiling — `cost_guard.py` defaults to ~$0.90/response (well under $5), and `CostBudget.from_dollar_cap(5.0)` is exposed for callers that want the hard ceiling.

**Type/name consistency check:**
- `Dataset.query()` returns `list[dict[str, Any]]` — used identically in `tools/facets.py`, `tools/distribution.py`, `tools/sample.py`, `tools/search.py`. ✓
- `enforce_budget(payload, budget)` signature consistent across all four tools. ✓
- `CostBudget(max_input_tokens=...)` — same kwarg used in tests and call sites. ✓
- `_build_where(filters)` reused by both `distribution.py` and `sample.py` — sample.py imports it from distribution.py (intentional cross-module reuse, documented in Task 8). ✓
- `NARRATIVE_COLUMNS` defined once in `tools/facets.py`, imported by `tools/sample.py`. ✓
- Tool names in `TOOL_SPECS` (server.py) match the names tested in `test_server_integration.py`. ✓

**Placeholder scan:** No `TODO`/`fill in`/`similar to Task N`/"appropriate error handling" hits. Every step contains the actual code or the actual command.

---

Plan complete and saved to `docs/superpowers/plans/2026-04-27-nemotron-kr-mcp.md`. Two execution options:

1. **Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration.
2. **Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints.

Which approach?
