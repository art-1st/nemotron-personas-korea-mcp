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
