from __future__ import annotations

import argparse

from nemotron_kr_mcp.server import run


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="nemotron-kr-mcp",
        description=(
            "Run the Nemotron-Personas-Korea MCP server (stdio transport). "
            "Resolves the parquet path from --parquet > $NEMOTRON_KR_PARQUET > ./data/personas.parquet."
        ),
    )
    parser.add_argument(
        "--parquet",
        metavar="PATH",
        help="Absolute path to personas.parquet. Overrides $NEMOTRON_KR_PARQUET and the bundled default.",
    )
    args = parser.parse_args()
    run(parquet_path=args.parquet)


if __name__ == "__main__":
    main()
