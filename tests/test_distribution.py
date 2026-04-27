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
