"""DuckDB-backed accessor for the Nemotron-Personas-Korea parquet."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import duckdb

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "personas.parquet"


class Dataset:
    def __init__(self, parquet_path: Path | str | None = None) -> None:
        path = Path(parquet_path) if parquet_path else Path(
            os.environ.get("NEMOTRON_KR_PARQUET", DEFAULT_PATH)
        )
        if not path.exists():
            raise FileNotFoundError(f"parquet not found at {path}")
        self.path = path
        self._con = duckdb.connect()
        self._con.execute(
            f"CREATE VIEW personas AS SELECT * FROM read_parquet('{str(path)}')"
        )
        self._columns: tuple[str, ...] = tuple(
            r[0] for r in self._con.execute("DESCRIBE personas").fetchall()
        )

    def columns(self) -> tuple[str, ...]:
        return self._columns

    def row_count(self) -> int:
        return self._con.execute("SELECT COUNT(*) FROM personas").fetchone()[0]

    def distinct(self, column: str) -> list[str]:
        if column not in self._columns:
            raise ValueError(f"{column!r} is not a known column")
        rows = self._con.execute(
            f'SELECT DISTINCT "{column}" FROM personas WHERE "{column}" IS NOT NULL ORDER BY 1'
        ).fetchall()
        return [r[0] for r in rows]

    def query(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        cur = self._con.execute(sql, params or [])
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def close(self) -> None:
        self._con.close()
