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
