# nemotron-kr-mcp

[NVIDIA Nemotron-Personas-Korea](https://huggingface.co/datasets/nvidia/Nemotron-Personas-Korea) 합성 페르소나 데이터셋(CC BY 4.0)을 MCP 서버로 노출합니다. LLM이 토큰 예산을 초과하지 않으면서 11.1만 명 규모의 한국인 페르소나 코퍼스에 인구통계학적 질문을 던질 수 있게 해 줍니다.

## 설치

Python 3.13 과 [`uv`](https://docs.astral.sh/uv/) 가 필요합니다.

```bash
uv sync --extra dev
uv run pytest -q
```

데이터셋 parquet (220 MB, git 추적 대상 아님) 은 저장소 바깥에 두는 것을 권장합니다 — 추천 위치: `~/dev/datasets/nemotron-kr/personas.parquet`. 경로 결정 우선순위는 다음과 같습니다.

1. `--parquet /절대/경로/personas.parquet` (CLI 플래그, 권장)
2. `$NEMOTRON_KR_PARQUET` (환경 변수)
3. `./data/personas.parquet` (저장소 안에 사본을 둔 경우의 폴백)

## 실행

```bash
# 명시적 경로 지정 (권장)
uv run nemotron-kr-mcp --parquet ~/dev/datasets/nemotron-kr/personas.parquet

# 또는 환경 변수 사용
NEMOTRON_KR_PARQUET=~/dev/datasets/nemotron-kr/personas.parquet uv run nemotron-kr-mcp
```

stdio 위에서 MCP 프로토콜로 통신합니다.

## Claude Code 연결

`~/.claude/settings.json` (또는 프로젝트의 `.claude/settings.json`) 에 다음을 추가합니다.

```json
{
  "mcpServers": {
    "nemotron-kr": {
      "command": "uv",
      "args": [
        "--directory", "/Users/yoonhwan/mcp/nemotron-personas-korea-mcp",
        "run", "nemotron-kr-mcp",
        "--parquet", "/Users/yoonhwan/dev/datasets/nemotron-kr/personas.parquet"
      ]
    }
  }
}
```

`--parquet` 인자로 데이터셋을 저장소 밖에 두면, MCP 서버는 어디서든 설치하고 공용/캐시된 parquet 위치를 가리키게 할 수 있습니다.

Claude Code 가 서버를 언제 호출해야 할지 알 수 있도록 동봉된 skill 도 함께 설치합니다.

```bash
mkdir -p ~/.claude/skills
ln -s "$(pwd)/skill/nemotron-kr" ~/.claude/skills/nemotron-kr
```

## 도구

| 도구 | 용도 |
|---|---|
| `dataset_summary` | 스키마, 행 수, 시도 목록, 연령대 라벨 |
| `list_facet_values` | 범주형 컬럼의 고유값 |
| `search_occupations` | 한국어 `occupation` 필드 부분일치 검색 |
| `query_distribution` | 필터 + group_by + count/ratio 집계 |
| `sample_personas` | 최대 50건 샘플, 서사 필드는 옵션 |

## 비용 가드

모든 도구는 응답을 직렬화하기 전에 `cost_guard.enforce_budget` 으로 예상 응답을 점검합니다. 기본 상한은 입력 토큰 60K (Claude Opus 입력 비용 기준 약 $0.90) 로, 설정된 $5 하드 상한보다 충분히 낮습니다. 예산을 초과하는 요청은 한국어 오류 메시지와 함께 거부되며, 모델에게 어떻게 범위를 좁힐지 알려 줍니다.

호출 단위로 재정의하려면 Python 에서 `budget=CostBudget(...)` 을 넘기면 됩니다. LLM 이 스스로 안전벨트를 풀지 못하도록 MCP 표면에는 노출하지 않습니다.

## 라이선스

코드: MIT. 데이터셋: CC BY 4.0 © NVIDIA.
