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
