---
name: nemotron-kr
description: 한국인 인구통계학적·지리적 분포 기반 합성 페르소나 데이터셋(Nemotron-Personas-Korea, 111,112명) 조회. 사용자가 한국의 직종/연령/지역 비율, 페르소나 샘플, 인구학적 분포를 묻거나 "경기도 20대", "30대 직종 분포", "서울 미혼" 같은 표현이 나오면 사용. nemotron-kr-mcp MCP 서버가 등록되어 있어야 함.
---

# Nemotron-Personas-Korea 사용 가이드

이 skill은 `nemotron-kr-mcp` MCP 서버를 통해 NVIDIA Nemotron-Personas-Korea 데이터셋(111,112명 합성 페르소나, CC BY 4.0)을 조회한다. 모든 도구에 **응답 토큰 예산 가드**(기본 60K 토큰 ≈ $0.90)가 걸려 있으므로 너무 넓은 쿼리는 거부되고 좁히라는 안내가 돌아온다.

## 사용 가능한 도구

| 도구 | 용도 |
|---|---|
| `dataset_summary` | 컬럼 목록, 시도 17개, 연령대 라벨 등 메타데이터 |
| `list_facet_values` | 한 컬럼의 고유값 목록 (`province`, `education_level` 등) |
| `search_occupations` | 자유 텍스트 직종을 키워드로 부분일치 검색 |
| `query_distribution` | 필터 + group_by 집계, count 또는 ratio |
| `sample_personas` | 필터 조건의 페르소나를 1~50명 샘플 (서사 필드 옵션) |

## 핵심 규칙

1. **고카디널리티 컬럼(occupation, district, family_type)을 group_by 시 항상 top_n이 적용됨** (기본 20). 결과가 잘리면 `top_n`을 명시해서 다시 호출.
2. **IT 직종처럼 카테고리 매핑이 필요한 경우**: 먼저 `search_occupations(keywords=[...])`로 매칭되는 직종 문자열 목록과 카운트를 확인한 뒤, `query_distribution`의 `filters.occupation_contains`(키워드) 또는 `filters.occupation`(정확 일치 리스트)에 넘긴다.
3. **연령대 표현**: `age_min`/`age_max` 정수 범위 또는 `age_groups: ["20대","30대"]` 라벨 리스트. 라벨은 `19대`/`20대`/.../`90대` 9가지.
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
   → 응답의 `total_filtered`(IT 인원), `total_in_baseline`(경기 20-30대 전체),
      `ratio_of_baseline`(비율)을 사용자에게 그대로 보고.
```

핵심: **두 번 부른다.** 1단계 없이 키워드를 추측하면 직종 누락이 생긴다. 실제 응답 예: `total_filtered=265, total_in_baseline=8695, ratio_of_baseline=0.0305 → "약 3.05%"`.

## 예시 2: "연령대별 직종 분포 정리해줘"

```
1) query_distribution(
     group_by=["age_group", "occupation"],
     top_n=45,        # 9 연령대 × 상위 5개 직종 = 45
     metric="ratio"
   )
   → 각 (연령대, 직종) 조합의 카운트와 전체 대비 비율.
```

해석 시 주의: `metric="ratio"`이고 group_by가 두 컬럼인 경우, 비율 분모는 **필터 후 전체 인원**이다. "20대 안에서의 비율"을 원하면 연령대별로 따로 호출해야 한다 — `filters={"age_groups":["20대"]}`로 9번 부르거나, 한 번 부른 결과를 연령대 합으로 정규화.

## 흔한 실수와 회피

- ❌ `group_by=["occupation"]`를 `top_n` 없이 호출 → 결과가 기본 20개로 잘려서 "전체 직종 분포"라고 답하지 말 것. 응답의 `top_n`과 `total_filtered`를 항상 확인하고 사용자에게 명시.
- ❌ `sample_personas(limit=50, include_narrative=true)`를 무필터로 호출 → 토큰 예산을 초과해 거부됨. 항상 `filters`를 먼저 좁힐 것.
- ❌ 페르소나 텍스트의 일부분을 인용해 통계처럼 일반화하지 말 것. 통계는 `query_distribution`만 사용.
- ❌ `province` 값에 `"경기도"` 사용하지 말 것 — 데이터는 시도 약칭(`"경기"`, `"서울"`, `"전남"` 등)을 쓴다. 모르면 `dataset_summary` 또는 `list_facet_values(column="province")`로 확인.

## 라이선스 표기

데이터셋 결과를 사용자에게 보여줄 때 "NVIDIA Nemotron-Personas-Korea (CC BY 4.0)"를 한 번이라도 명시.
