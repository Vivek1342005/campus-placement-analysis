"""Execute SQL analytical queries against the campus placement SQLite DBMS."""

import json
from pathlib import Path
import sqlite3
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "campus_placement.db"
QUERIES_PATH = ROOT_DIR / "sql" / "analysis_queries.sql"
OUTPUTS_DIR = ROOT_DIR / "outputs"


def parse_named_queries(sql_text: str) -> dict[str, str]:
    """Split SQL file into named queries marked with `-- name: <query_name>`."""
    queries: dict[str, str] = {}
    current_name: str | None = None
    buffer: list[str] = []

    for line in sql_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("-- name:"):
            if current_name and buffer:
                queries[current_name] = "\n".join(buffer).strip()
            current_name = stripped.split("-- name:", 1)[1].strip()
            buffer = []
        elif current_name is not None:
            buffer.append(line)

    if current_name and buffer:
        queries[current_name] = "\n".join(buffer).strip()

    return queries


def run_all_queries() -> dict[str, list[dict]]:
    """Run all named SQL queries and return results keyed by query name."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    sql_text = QUERIES_PATH.read_text(encoding="utf-8")
    named_queries = parse_named_queries(sql_text)

    results: dict[str, list[dict]] = {}
    with sqlite3.connect(DB_PATH) as conn:
        for name, sql in named_queries.items():
            df = pd.read_sql_query(sql, conn)
            results[name] = df.to_dict(orient="records")
            print(f"\n=== {name} ===")
            print(df.to_string(index=False))

    out_path = OUTPUTS_DIR / "sql_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved SQL results to {out_path}")
    return results


if __name__ == "__main__":
    run_all_queries()
