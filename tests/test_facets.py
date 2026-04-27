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
