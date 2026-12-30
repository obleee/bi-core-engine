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
from groq import Groq
from groq import APIStatusError, Groq

from src.guardrails import SQLValidationError, validate_and_sanitize_sql
from src.ingest import ingest_file
from src.schemas import AnalyticalPlan, DatasetProfile

load_dotenv(override=True)
groq_client = Groq(
    api_key=os.environ.get("GROQ_API_KEY"),
    timeout=15.0,
)
MODEL_CANDIDATES = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]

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


def _generate_with_fallback(
    system_prompt: str,
    messages: list[dict[str, str]],
    json_mode: bool = True,
) -> str:
    """Tries primary and backup Groq models across two fast passes on 429/503/504 errors."""
    last_err = None
    full_messages = [{"role": "system", "content": system_prompt}, *messages]
    kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}

    for _ in range(2):
        for model_name in MODEL_CANDIDATES:
            try:
                resp = groq_client.chat.completions.create(
                    model=model_name,
                    messages=full_messages,
                    temperature=0,
                    **kwargs,
                )
                return resp.choices[0].message.content
            except APIStatusError as e:
                last_err = e
                if e.status_code in {429, 503, 504}:
                    print(f"  [!] {model_name} busy ({e.status_code}), failing over to next model...", flush=True)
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
    schema_instruction = (
        f"\n\nReturn ONLY a valid JSON object matching this schema:\n"
        f"{json.dumps(AnalyticalPlan.model_json_schema(), indent=2)}"
    )
    sys_instruction = (
        SYSTEM_PROMPT.format(
            today=date.today().isoformat(),
            row_count=profile.row_count,
            schema_json=profile.model_dump_json(indent=2),
        )
        + schema_instruction
    )

    conversation: list[dict[str, str]] = [
        {"role": "user", "content": question}
    ]

    last_error = None
    for attempt in range(max_retries + 1):
        print(f"  [1/3] Generating SQL via Groq (attempt {attempt + 1})...", flush=True)
        raw_plan = _generate_with_fallback(
            system_prompt=sys_instruction,
            messages=conversation,
            json_mode=True,
        )
        plan: AnalyticalPlan = AnalyticalPlan.model_validate_json(raw_plan)

        try:
            print("  [2/3] Validating & executing DuckDB SQL...", flush=True)
            safe_sql = validate_and_sanitize_sql(plan.sql, profile)
            columns, rows = execute_duckdb(parquet_path, safe_sql)

            print("  [3/3] Generating summary insight...", flush=True)
            preview_data = [dict(zip(columns, r)) for r in rows[:30]]
            insight_text = _generate_with_fallback(
                system_prompt=(
                    "Summarize the query results in 2-3 direct, data-backed sentences. "
                    "Highlight top values, trends, or anomalies. Do not mention SQL."
                ),
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Question: {question}\n"
                            f"Total rows returned: {len(rows)}\n"
                            f"Data sample: {json.dumps(preview_data, default=str)}"
                        ),
                    }
                ],
                json_mode=False,
            )

            return {
                "plan": plan,
                "safe_sql": safe_sql,
                "columns": columns,
                "rows": rows,
                "insight": insight_text,
                "attempts": attempt + 1,
            }

        except (SQLValidationError, duckdb.Error) as err:
            last_error = str(err)
            print(f"  [!] SQL error on attempt {attempt + 1}: {last_error} — retrying...", flush=True)
            conversation.append(
                {"role": "assistant", "content": plan.model_dump_json()}
            )
            conversation.append(
                {
                    "role": "user",
                    "content": f"Your SQL failed with error: {last_error}. Fix the SQL and return a valid JSON AnalyticalPlan.",
                }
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

from src.guardrails import validate_multitable_sql
from src.semantic_model import (
    Relationship,
    TableInfo,
    build_schema_prompt,
    register_duckdb_views,
)

MULTITABLE_SYSTEM_PROMPT = """You are a Staff Data Analyst writing DuckDB SQL queries over a star-schema semantic model.
Today's date is {today}.

{schema_context}
{filter_note}

Rules:
1. Query ONLY the registered table views listed above. Wrap column names in double quotes if needed.
2. Join tables ONLY using explicit JOINs along the Active Relationships listed above. Never invent join keys and never join fact-to-fact or inactive relationships.
3. Always qualify column names with table aliases when joining multiple tables (e.g., s.OrderDate, p.ProductName) to avoid ambiguous column errors.
4. For string filtering, match exact sample values when available; otherwise use case-insensitive ILIKE '%term%'.
5. Handle NULLs safely (COALESCE or WHERE col IS NOT NULL) and protect divisions with NULLIF(denominator, 0).
6. Always alias aggregated columns cleanly (e.g., SUM(s.OrderQuantity * p.ProductPrice) AS total_revenue).
7. Keep result sets concise and aggregated for visualization (always include LIMIT <= 1000).
8. If the user asks for a column or metric that does not exist, use the closest valid column and explain the substitution in caveats.
"""


def ask_question_multitable(
    question: str,
    tables: list[TableInfo],
    relationships: list[Relationship],
    selected_territories: list[str] | None = None,
    date_range: tuple | None = None,
    max_retries: int = 2,
) -> dict:
    schema_context = build_schema_prompt(tables, relationships)
    filter_parts: list[str] = []
    if selected_territories:
        vals = ", ".join(str(v) for v in selected_territories)
        filter_parts.append(f"Territory filter pre-applied to views: {vals}")
    if date_range and len(date_range) == 2:
        filter_parts.append(
            f"Date range filter pre-applied to views: {date_range[0]} to {date_range[1]}"
        )
    filter_note = (
        "\nActive Global Filters (already applied inside the views ? do not tell the user data is missing outside this window):\n- "
        + "\n- ".join(filter_parts)
        + "\n"
        if filter_parts
        else ""
    )

    schema_instruction = (
        f"\n\nReturn ONLY a valid JSON object matching this schema:\n"
        f"{json.dumps(AnalyticalPlan.model_json_schema(), indent=2)}"
    )
    sys_instruction = (
        MULTITABLE_SYSTEM_PROMPT.format(
            today=date.today().isoformat(),
            schema_context=schema_context,
            filter_note=filter_note,
        )
        + schema_instruction
    )

    conversation: list[dict[str, str]] = [
        {"role": "user", "content": question}
    ]

    last_error = None
    with duckdb.connect(":memory:") as con:
        con.execute("SET memory_limit='512MB';")
        con.execute("SET threads=2;")
        register_duckdb_views(
            con,
            tables,
            relationships,
            selected_territories=selected_territories,
            date_range=date_range,
        )

        for attempt in range(max_retries + 1):
            print(f"  [1/3] Generating multi-table SQL via Groq (attempt {attempt + 1})...", flush=True)
            raw_plan = _generate_with_fallback(
                system_prompt=sys_instruction,
                messages=conversation,
                json_mode=True,
            )
            plan: AnalyticalPlan = AnalyticalPlan.model_validate_json(raw_plan)

            try:
                print("  [2/3] Validating & executing multi-table DuckDB SQL...", flush=True)
                safe_sql = validate_multitable_sql(plan.sql, con)
                cursor = con.execute(safe_sql)
                columns = [desc[0] for desc in cursor.description]
                rows = cursor.fetchall()

                print("  [3/3] Generating summary insight...", flush=True)
                preview_data = [dict(zip(columns, r)) for r in rows[:30]]
                insight_text = _generate_with_fallback(
                    system_prompt=(
                        "Summarize the query results in 2-3 direct, data-backed sentences. "
                        "Highlight top values, trends, or anomalies. Do not mention SQL."
                    ),
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                f"Question: {question}\n"
                                f"Total rows returned: {len(rows)}\n"
                                f"Data sample: {json.dumps(preview_data, default=str)}"
                            ),
                        }
                    ],
                    json_mode=False,
                )

                return {
                    "plan": plan,
                    "safe_sql": safe_sql,
                    "columns": columns,
                    "rows": rows,
                    "insight": insight_text,
                    "attempts": attempt + 1,
                }

            except (SQLValidationError, ValueError, duckdb.Error) as err:
                last_error = str(err)
                print(f"  [!] Multi-table SQL error on attempt {attempt + 1}: {last_error} ? retrying...", flush=True)
                conversation.append(
                    {"role": "assistant", "content": plan.model_dump_json()}
                )
                conversation.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your SQL failed with error: {last_error}. "
                            "Fix the SQL and return a valid JSON AnalyticalPlan."
                        ),
                    }
                )

    raise RuntimeError(f"Failed after {max_retries + 1} attempts. Last error: {last_error}")
