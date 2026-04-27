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
