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
