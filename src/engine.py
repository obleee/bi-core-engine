import socket

_orig_getaddrinfo = socket.getaddrinfo
socket.getaddrinfo = lambda *args, **kwargs: [
    res for res in _orig_getaddrinfo(*args, **kwargs) if res[0] == socket.AF_INET
]

import json
import os
import sys
from datetime import date
from pathlib import Path
import duckdb
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from src.guardrails import SQLValidationError, validate_and_sanitize_sql
from src.ingest import ingest_file
from src.schemas import AnalyticalPlan, DatasetProfile

load_dotenv()
client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=10_000),  # 10s timeout per call
)
MODEL_CANDIDATES = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]

SYSTEM_PROMPT = """You are a Staff Data Analyst writing DuckDB SQL queries.
Today's date is {today}.
You are querying a single table named `dataset` with {row_count} rows.

Schema & Statistical Profile:
{schema_json}

Rules:
1. Query ONLY the table `dataset`. Wrap column names in double quotes if needed.
2. For string filtering, match exact values from `sample_values` when available; otherwise use case-insensitive `ILIKE '%term%'`.
3. Handle NULLs safely (e.g., COALESCE or WHERE col IS NOT NULL) and protect divisions with `NULLIF(denominator, 0)`.
4. Always alias aggregated columns cleanly (e.g., `SUM(revenue) AS total_revenue`).
5. Keep result sets concise and aggregated for visualization (always include `LIMIT` <= 1000).
6. If the user asks for a column or metric that does not exist in the schema, use the closest valid column and explain the substitution in caveats.
7. Inspect min_value and null_percentage in the profile. If a numeric metric like tenure has negative anomalies (min_value < 0) where negatives are invalid, exclude them (e.g., WHERE tenure >= 0) and note the excluded row count in caveats.
"""


def _generate_with_fallback(contents, config: types.GenerateContentConfig):
    """Tries primary and backup models across two fast passes on 429/503/504 errors."""
    last_err = None
    for _ in range(2):
        for model_name in MODEL_CANDIDATES:
            try:
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except errors.APIError as e:
                last_err = e
                if e.code in {429, 503, 504}:
                    print(f"  [!] {model_name} busy ({e.code}), failing over to next model...", flush=True)
                    continue
                raise
    raise last_err


def execute_duckdb(parquet_path: Path, safe_sql: str) -> tuple[list[str], list[tuple]]:
    con = duckdb.connect(":memory:")
    con.execute("SET memory_limit='512MB';")
    con.execute("SET threads=2;")
    # Materialize Parquet into RAM first, then lock down all disk/network access
    con.execute(f"CREATE TABLE dataset AS SELECT * FROM '{parquet_path.as_posix()}';")
    con.execute("SET enable_external_access=false;")

    cursor = con.execute(safe_sql)
    col_names = [desc[0] for desc in cursor.description]
    rows = cursor.fetchall()
    con.close()
    return col_names, rows


def ask_question(question: str, parquet_path: Path, profile: DatasetProfile, max_retries: int = 2) -> dict:
    sys_instruction = SYSTEM_PROMPT.format(
        today=date.today().isoformat(),
        row_count=profile.row_count,
        schema_json=profile.model_dump_json(indent=2),
    )

    conversation: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=question)])
    ]

    last_error = None
    for attempt in range(max_retries + 1):
        print(f"  [1/3] Generating SQL via Gemini (attempt {attempt + 1})...", flush=True)
        response = _generate_with_fallback(
            contents=conversation,
            config=types.GenerateContentConfig(
                system_instruction=sys_instruction,
                response_mime_type="application/json",
                response_schema=AnalyticalPlan,
                temperature=0.0,
            ),
        )
        plan: AnalyticalPlan = response.parsed

        try:
            print("  [2/3] Validating & executing DuckDB SQL...", flush=True)
            safe_sql = validate_and_sanitize_sql(plan.sql, profile)
            columns, rows = execute_duckdb(parquet_path, safe_sql)

            print("  [3/3] Generating summary insight...", flush=True)
            preview_data = [dict(zip(columns, r)) for r in rows[:30]]
            insight_resp = _generate_with_fallback(
                contents=(
                    f"Question: {question}\n"
                    f"Total rows returned: {len(rows)}\n"
                    f"Data sample: {json.dumps(preview_data, default=str)}"
                ),
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "Summarize the query results in 2-3 direct, data-backed sentences. "
                        "Highlight top values, trends, or anomalies. Do not mention SQL."
                    ),
                    temperature=0.2,
                ),
            )

            return {
                "plan": plan,
                "safe_sql": safe_sql,
                "columns": columns,
                "rows": rows,
                "insight": insight_resp.text,
                "attempts": attempt + 1,
            }

        except (SQLValidationError, duckdb.Error) as err:
            last_error = str(err)
            print(f"  [!] SQL error on attempt {attempt + 1}: {last_error} — retrying...", flush=True)
            conversation.append(
                types.Content(role="model", parts=[types.Part.from_text(text=plan.model_dump_json())])
            )
            conversation.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=f"Your SQL failed with error: {last_error}. Fix the SQL and return a valid AnalyticalPlan."
                        )
                    ],
                )
            )

    raise RuntimeError(f"Failed after {max_retries + 1} attempts. Last error: {last_error}")


def run_cli(file_path: str):
    print(f"Ingesting and profiling: {file_path}...", flush=True)
    parquet_path, profile = ingest_file(file_path)
    print(f"Ready! Loaded {profile.row_count} rows and {len(profile.columns)} columns.\n", flush=True)

    while True:
        question = input("Ask a question (or 'exit'): ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        try:
            result = ask_question(question, parquet_path, profile)
            plan: AnalyticalPlan = result["plan"]

            print("\n=== EXECUTIVE INSIGHT ===")
            print(result["insight"])
            if plan.caveats:
                print(f"\n[Caveat] {plan.caveats}")
            print(f"\n=== CHART: {plan.chart_spec.chart_type.upper()} (X: {plan.chart_spec.x_axis}, Y: {plan.chart_spec.y_axis}) ===")
            print(f"\n=== SQL ===\n{result['safe_sql']}")
            print("\n=== DATA (Top 15) ===")
            print(" | ".join(result["columns"]))
            print("-" * 50)
            for r in result["rows"][:15]:
                print(" | ".join(str(val) for val in r))
            print()

        except Exception as e:
            print(f"\n[ERROR] {e}\n", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run python -m src.engine path/to/your_file.xlsx")
        sys.exit(1)
    run_cli(sys.argv[1])