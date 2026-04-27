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
