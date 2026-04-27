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
