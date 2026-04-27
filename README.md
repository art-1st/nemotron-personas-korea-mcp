# nemotron-kr-mcp

An MCP server over the [NVIDIA Nemotron-Personas-Korea](https://huggingface.co/datasets/nvidia/Nemotron-Personas-Korea) synthetic persona dataset (CC BY 4.0). Lets an LLM ask demographic questions about a 111K-row Korean persona corpus without blowing token budgets.

## Install

Requires Python 3.13 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
uv run pytest -q
```

The dataset parquet is expected at `./data/personas.parquet` (220 MB, not tracked in git). Override with `NEMOTRON_KR_PARQUET=/abs/path.parquet`.

## Run

```bash
uv run nemotron-kr-mcp
```

Speaks MCP over stdio.

## Wire into Claude Code

Add to `~/.claude/settings.json` (or project `.claude/settings.json`):

```json
{
  "mcpServers": {
    "nemotron-kr": {
      "command": "uv",
      "args": ["--directory", "/Users/yoonhwan/dev/datasets/nemotron-kr", "run", "nemotron-kr-mcp"]
    }
  }
}
```

Install the bundled skill so Claude Code knows when to invoke the server:

```bash
mkdir -p ~/.claude/skills
ln -s "$(pwd)/skill/nemotron-kr" ~/.claude/skills/nemotron-kr
```

## Tools

| Tool | Purpose |
|---|---|
| `dataset_summary` | Schema, row count, province list, age-group labels |
| `list_facet_values` | Distinct values of a categorical column |
| `search_occupations` | Substring search over the Korean `occupation` field |
| `query_distribution` | Filter + group_by + count/ratio |
| `sample_personas` | Up to 50 records, narrative fields opt-in |

## Cost guard

Every tool runs the planned response through `cost_guard.enforce_budget` before returning. Default cap is 60K input tokens (≈ $0.90 of Claude Opus input cost), well under the configured $5 hard ceiling. Oversize requests fail with a Korean-language error telling the model how to narrow.

Override per-call by passing `budget=CostBudget(...)` from Python; not exposed via MCP to keep the LLM from disabling its own seatbelt.

## License

Code: MIT. Dataset: CC BY 4.0 © NVIDIA.
