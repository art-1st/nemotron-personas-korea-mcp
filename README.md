# nemotron-kr-mcp

An MCP server over the [NVIDIA Nemotron-Personas-Korea](https://huggingface.co/datasets/nvidia/Nemotron-Personas-Korea) synthetic persona dataset (CC BY 4.0). Lets an LLM ask demographic questions about a 111K-row Korean persona corpus without blowing token budgets.

## Install

Requires Python 3.13 and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
uv run pytest -q
```

The dataset parquet (220 MB, not tracked in git) lives outside the repo — recommended location: `~/dev/datasets/nemotron-kr/personas.parquet`. Resolution order:

1. `--parquet /abs/path/personas.parquet` (CLI flag, recommended)
2. `$NEMOTRON_KR_PARQUET` (environment variable)
3. `./data/personas.parquet` (bundled fallback if you keep a copy in-tree)

## Run

```bash
# explicit path (recommended)
uv run nemotron-kr-mcp --parquet ~/dev/datasets/nemotron-kr/personas.parquet

# or use the env var
NEMOTRON_KR_PARQUET=~/dev/datasets/nemotron-kr/personas.parquet uv run nemotron-kr-mcp
```

Speaks MCP over stdio.

## Wire into Claude Code

Add to `~/.claude/settings.json` (or project `.claude/settings.json`):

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

The `--parquet` arg keeps the dataset out of the repo so the MCP server can be installed from anywhere while pointing at a shared/cached parquet location.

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
