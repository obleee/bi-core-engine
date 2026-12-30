import sqlglot
from sqlglot import exp
from src.schemas import DatasetProfile


class SQLValidationError(Exception):
    pass


BLOCKED_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet", "read_json",
    "getenv", "copy", "export", "attach", "load", "install"
}


def validate_and_sanitize_sql(sql: str, profile: DatasetProfile) -> str:
    try:
        parsed = sqlglot.parse_one(sql, read="duckdb")
    except sqlglot.errors.ParseError as e:
        raise SQLValidationError(f"SQL syntax error: {e}") from e

    if not isinstance(parsed, exp.Select):
        raise SQLValidationError("Only SELECT queries are permitted.")

    for forbidden in (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command):
        if parsed.find(forbidden):
            raise SQLValidationError(f"Forbidden SQL operation detected: {forbidden.__name__}")

    for func in parsed.find_all(exp.Anonymous, exp.Func):
        func_name = func.name.lower()
        if func_name in BLOCKED_FUNCTIONS:
            raise SQLValidationError(f"Forbidden function: {func_name}")

    cte_names = {cte.alias_or_name.lower() for cte in parsed.find_all(exp.CTE)}
    for table in parsed.find_all(exp.Table):
        t_name = table.name.lower()
        if t_name != "dataset" and t_name not in cte_names:
            raise SQLValidationError(f"Unauthorized table reference '{table.name}'. Query 'dataset' only.")

    limit_node = parsed.args.get("limit")
    if limit_node is None:
        parsed = parsed.limit(1000)

    return parsed.sql(dialect="duckdb")

import re
import duckdb

_FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|COPY|EXPORT|IMPORT|"
    r"PRAGMA|INSTALL|LOAD|TRUNCATE|READ_CSV|READ_CSV_AUTO|READ_PARQUET|READ_JSON|GLOB)\b",
    flags=re.IGNORECASE,
)


def validate_multitable_sql(sql: str, con: duckdb.DuckDBPyConnection) -> str:
    """Validate read-only SQL (including JOINs) against registered DuckDB views."""
    cleaned = sql.strip().rstrip(";").strip()
    # Strip string literals & SQL comments before scanning keywords
    scrubbed = re.sub(r"--.*?$|/\*.*?\*/|'(?:''|[^'])*'", " ", cleaned, flags=re.MULTILINE | re.DOTALL)

    if not re.match(r"^\s*(SELECT|WITH)\b", scrubbed, flags=re.IGNORECASE):
        raise ValueError("Only SELECT/WITH queries are allowed.")
    if ";" in scrubbed:
        raise ValueError("Multiple SQL statements are not permitted.")

    bad = _FORBIDDEN_SQL.search(scrubbed)
    if bad:
        raise ValueError(f"Disallowed SQL keyword: {bad.group(1)}")

    # Pre-validate table names, column names, and JOIN syntax directly in DuckDB
    con.execute(f"EXPLAIN {cleaned}")
    return cleaned