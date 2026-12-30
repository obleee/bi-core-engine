from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Literal

import duckdb
from pydantic import BaseModel, Field

MODEL_CONFIG_FILE = Path("dashboards/model.json")
PARQUET_CACHE_DIR = Path("data/_parquet_cache")

Cardinality = Literal["many-to-one", "one-to-many", "one-to-one", "many-to-many"]
JoinType = Literal["LEFT JOIN", "INNER JOIN"]


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ColumnInfo(BaseModel):
    name: str
    dtype: str
    samples: list[str] = Field(default_factory=list)


class TableInfo(BaseModel):
    name: str
    source_file: str
    parquet_path: str
    row_count: int
    columns: list[ColumnInfo]


class Relationship(BaseModel):
    id: str
    from_table: str
    from_column: str
    to_table: str
    to_column: str
    cardinality: Cardinality = "many-to-one"
    join_type: JoinType = "LEFT JOIN"
    active: bool = True
    match_rate: float = 1.0  # fraction of distinct from_column values found in to_column


class ModelConfig(BaseModel):
    folder_path: str
    relationships: list[Relationship] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _quote_path(path: Path) -> str:
    return path.as_posix().replace("'", "''")

def _csv_to_parquet(con: duckdb.DuckDBPyConnection, file_path: Path, pq_path: Path) -> None:
    src = _quote_path(file_path)
    dst = _quote_path(pq_path)
    try:
        con.execute(
            f"COPY (SELECT * FROM read_csv_auto('{src}', sample_size=-1)) "
            f"TO '{dst}' (FORMAT PARQUET)"
        )
    except duckdb.InvalidInputException as err:
        if "utf-8" not in str(err).lower() and "unicode" not in str(err).lower():
            raise
        # Fallback for Windows-1252 / Latin-1 / UTF-16 CSVs without dropping rows
        tmp_utf8 = pq_path.with_suffix(".utf8.tmp.csv")
        try:
            raw_bytes = file_path.read_bytes()
            if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
                text = raw_bytes.decode("utf-16")
            else:
                try:
                    text = raw_bytes.decode("cp1252")
                except UnicodeDecodeError:
                    text = raw_bytes.decode("latin-1")
            tmp_utf8.write_text(text, encoding="utf-8", newline="")
            tmp_src = _quote_path(tmp_utf8)
            con.execute(
                f"COPY (SELECT * FROM read_csv_auto('{tmp_src}', sample_size=-1)) "
                f"TO '{dst}' (FORMAT PARQUET)"
            )
        finally:
            tmp_utf8.unlink(missing_ok=True)



def _normalize_key(col_name: str) -> str:
    """Normalize column names for FK/PK matching (e.g., 'Territory Key' -> 'territorykey')."""
    return re.sub(r"[^a-z0-9]", "", col_name.lower())


def _dtype_family(dtype: str) -> str:
    d = dtype.upper()
    if any(t in d for t in ("INT", "BIGINT", "SMALLINT", "HUGEINT", "DOUBLE", "FLOAT", "DECIMAL")):
        return "numeric"
    if any(t in d for t in ("DATE", "TIMESTAMP")):
        return "temporal"
    return "text"


def sanitize_table_name(filename_stem: str) -> str:
    """Convert CSV filenames into clean SQL table names (strips common 'AdventureWorks' prefix)."""
    cleaned = re.sub(r"^adventureworks[\s_-]*", "", filename_stem, flags=re.IGNORECASE)
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", cleaned).strip("_").lower()
    if not cleaned:
        cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", filename_stem).strip("_").lower()
    if cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned


# ---------------------------------------------------------------------------
# Folder Ingestion & Profiling
# ---------------------------------------------------------------------------
def ingest_folder(folder_path: Path, cache_dir: Path = PARQUET_CACHE_DIR) -> list[TableInfo]:
    """Ingest all CSV/Parquet files in a folder into cached Parquet files and profile each table."""
    if not folder_path.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        [p for p in folder_path.iterdir() if p.is_file() and p.suffix.lower() in {".csv", ".parquet"}]
    )
    if not files:
        raise ValueError(f"No .csv or .parquet files found in {folder_path}")

    tables: list[TableInfo] = []
    used_names: set[str] = set()

    with duckdb.connect() as con:
        for file_path in files:
            base_name = sanitize_table_name(file_path.stem)
            table_name = base_name
            suffix = 2
            while table_name in used_names:
                table_name = f"{base_name}_{suffix}"
                suffix += 1
            used_names.add(table_name)

            if file_path.suffix.lower() == ".parquet":
                pq_path = file_path
            else:
                pq_path = cache_dir / f"{table_name}.parquet"
                # Rebuild cache only if missing or source CSV is newer
                if not pq_path.exists() or file_path.stat().st_mtime > pq_path.stat().st_mtime:
                    
                    _csv_to_parquet(con, file_path, pq_path)

            pq_sql = _quote_path(pq_path)
            row_count = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{pq_sql}')").fetchone()[0])
            desc_rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{pq_sql}')").fetchall()

            cols: list[ColumnInfo] = []
            for col_name, dtype, *_ in desc_rows:
                qcol = _quote_ident(col_name)
                sample_rows = con.execute(
                    f"SELECT DISTINCT CAST({qcol} AS VARCHAR) FROM read_parquet('{pq_sql}') "
                    f"WHERE {qcol} IS NOT NULL LIMIT 3"
                ).fetchall()
                samples = [str(r[0])[:40] for r in sample_rows]
                cols.append(ColumnInfo(name=col_name, dtype=dtype, samples=samples))

            tables.append(
                TableInfo(
                    name=table_name,
                    source_file=file_path.name,
                    parquet_path=str(pq_path),
                    row_count=row_count,
                    columns=cols,
                )
            )

    return tables


# ---------------------------------------------------------------------------
# Auto-Detect Relationships (Power BI-style FK/PK inference)
# ---------------------------------------------------------------------------
def _candidate_pair_match(t1: TableInfo, c1: ColumnInfo, t2: TableInfo, c2: ColumnInfo) -> bool:
    n1, n2 = _normalize_key(c1.name), _normalize_key(c2.name)
    if _dtype_family(c1.dtype) != _dtype_family(c2.dtype):
        return False

    # 1. Exact normalized match on key/id/code/date columns (e.g., ProductKey == ProductKey)
    key_tokens = ("key", "id", "code", "date", "sku", "number", "no")
    if n1 == n2 and (any(tok in n1 for tok in key_tokens) or n1 in {"country", "region", "date"}):
        return True

    # 2. Classic AdventureWorks pattern: sales.OrderDate <-> calendar.Date
    if n1 in {"orderdate", "stockdate", "returndate"} and n2 == "date":
        return True
    if n2 in {"orderdate", "stockdate", "returndate"} and n1 == "date":
        return True

    # 3. Prefix mismatch: sales.TerritoryKey <-> territories.SalesTerritoryKey
    if (n1.endswith("key") and n2.endswith("key")) and (n1 in n2 or n2 in n1):
        return True
    if (n1.endswith("id") and n2.endswith("id")) and (n1 in n2 or n2 in n1):
        return True

    return False


def detect_relationships(tables: list[TableInfo], min_overlap: float = 0.5) -> list[Relationship]:
    """Inspect column names, cardinality, and value overlap in DuckDB to infer relationships."""
    detected: list[Relationship] = []
    seen_pairs: set[tuple[str, str, str, str]] = set()

    with duckdb.connect() as con:
        for t in tables:
            con.execute(
                f"CREATE OR REPLACE VIEW {_quote_ident(t.name)} AS "
                f"SELECT * FROM read_parquet('{_quote_path(Path(t.parquet_path))}')"
            )

        # Cache distinct / non-null stats per (table, col)
        stats: dict[tuple[str, str], tuple[int, int]] = {}

        def get_stats(tname: str, cname: str) -> tuple[int, int]:
            key = (tname, cname)
            if key not in stats:
                row = con.execute(
                    f"SELECT COUNT({_quote_ident(cname)}), COUNT(DISTINCT {_quote_ident(cname)}) "
                    f"FROM {_quote_ident(tname)}"
                ).fetchone()
                stats[key] = (int(row[0]), int(row[1]))
            return stats[key]

        for i in range(len(tables)):
            for j in range(i + 1, len(tables)):
                t1, t2 = tables[i], tables[j]
                for c1 in t1.columns:
                    for c2 in t2.columns:
                        if not _candidate_pair_match(t1, c1, t2, c2):
                            continue

                        nn1, d1 = get_stats(t1.name, c1.name)
                        nn2, d2 = get_stats(t2.name, c2.name)
                        if d1 <= 1 or d2 <= 1:
                            continue

                        u1 = (nn1 == d1)
                        u2 = (nn2 == d2)

                        # Orient as Fact (from) -> Dimension (to) when one side is unique
                        if u1 and not u2:
                            ft, fc, tt, tc = t2, c2, t1, c1
                            card: Cardinality = "many-to-one"
                            denom = d2
                        elif u2 and not u1:
                            ft, fc, tt, tc = t1, c1, t2, c2
                            card = "many-to-one"
                            denom = d1
                        elif u1 and u2:
                            # Smaller table is usually the lookup/dim side
                            if t1.row_count >= t2.row_count:
                                ft, fc, tt, tc = t1, c1, t2, c2
                                denom = d1
                            else:
                                ft, fc, tt, tc = t2, c2, t1, c1
                                denom = d2
                            card = "one-to-one"
                        else:
                            # Skip noisy many-to-many auto-joins unless exact key name match
                            if _normalize_key(c1.name) != _normalize_key(c2.name):
                                continue
                            ft, fc, tt, tc = t1, c1, t2, c2
                            card = "many-to-many"
                            denom = d1

                        sig = (ft.name, fc.name, tt.name, tc.name)
                        if sig in seen_pairs:
                            continue

                        # Check actual key overlap rate
                        qfc, qtc = _quote_ident(fc.name), _quote_ident(tc.name)
                        qft, qtt = _quote_ident(ft.name), _quote_ident(tt.name)
                        overlap = con.execute(
                            f"SELECT COUNT(DISTINCT CAST(f.{qfc} AS VARCHAR)) "
                            f"FROM {qft} f INNER JOIN {qtt} d "
                            f"ON CAST(f.{qfc} AS VARCHAR) = CAST(d.{qtc} AS VARCHAR) "
                            f"WHERE f.{qfc} IS NOT NULL"
                        ).fetchone()[0]
                        match_rate = overlap / max(denom, 1)

                        if match_rate < min_overlap:
                            continue

                        seen_pairs.add(sig)
                        rel_id = f"{ft.name}.{fc.name}->{tt.name}.{tc.name}"
                        detected.append(
                            Relationship(
                                id=rel_id,
                                from_table=ft.name,
                                from_column=fc.name,
                                to_table=tt.name,
                                to_column=tc.name,
                                cardinality=card,
                                join_type="LEFT JOIN",
                                active=(card != "many-to-many"),
                                match_rate=round(match_rate, 3),
                            )
                        )

    return detected


# ---------------------------------------------------------------------------
# Persistence (dashboards/model.json)
# ---------------------------------------------------------------------------
def load_model_config(folder_path: Path) -> ModelConfig | None:
    if not MODEL_CONFIG_FILE.exists():
        return None
    raw = json.loads(MODEL_CONFIG_FILE.read_text(encoding="utf-8"))
    cfg = ModelConfig.model_validate(raw)
    if Path(cfg.folder_path).resolve() != folder_path.resolve():
        return None
    return cfg


def save_model_config(folder_path: Path, relationships: list[Relationship]) -> None:
    MODEL_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    cfg = ModelConfig(folder_path=str(folder_path), relationships=relationships)
    MODEL_CONFIG_FILE.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# DuckDB View Registration + Power BI-style Star-Schema Filter Propagation
# ---------------------------------------------------------------------------
def _find_col(table: TableInfo, candidates: tuple[str, ...]) -> str | None:
    norm_map = {_normalize_key(c.name): c.name for c in table.columns}
    for cand in candidates:
        if cand in norm_map:
            return norm_map[cand]
    return None


def get_multitable_filter_options(tables: list[TableInfo]) -> dict:
    """Discover Territory and Date filter candidates across all loaded tables."""
    territories: list[str] = []
    date_bounds = None

    with duckdb.connect() as con:
        for t in tables:
            pq_sql = _quote_path(Path(t.parquet_path))
            if not territories:
                tcol = _find_col(t, ("salesterritorykey", "territorykey", "territory", "region"))
                if tcol:
                    rows = con.execute(
                        f"SELECT DISTINCT {_quote_ident(tcol)} FROM read_parquet('{pq_sql}') "
                        f"WHERE {_quote_ident(tcol)} IS NOT NULL ORDER BY 1"
                    ).fetchall()
                    territories = [str(r[0]) for r in rows]

            if not date_bounds:
                dcol = _find_col(t, ("orderdate", "date"))
                if dcol:
                    row = con.execute(
                        f"SELECT MIN(TRY_CAST({_quote_ident(dcol)} AS DATE)), "
                        f"MAX(TRY_CAST({_quote_ident(dcol)} AS DATE)) "
                        f"FROM read_parquet('{pq_sql}')"
                    ).fetchone()
                    if row and row[0] and row[1]:
                        date_bounds = (row[0], row[1])

    return {"territories": territories, "date_bounds": date_bounds}


def register_duckdb_views(
    con: duckdb.DuckDBPyConnection,
    tables: list[TableInfo],
    relationships: list[Relationship],
    selected_territories: list[str] | None = None,
    date_range: tuple | None = None,
) -> None:
    """
    Register one DuckDB view per table with 1-hop dimension -> fact filter propagation.
    Uses internal `<table_name>__base` views to prevent circular references.
    """
    applied_filters: dict[str, set[str]] = {t.name: set() for t in tables}

    # Phase 1: Apply direct filters to each table's base view
    for t in tables:
        clauses: list[str] = []
        if selected_territories:
            tcol = _find_col(t, ("salesterritorykey", "territorykey", "territory", "region"))
            if tcol:
                vals = ", ".join("'" + v.replace("'", "''") + "'" for v in selected_territories)
                clauses.append(f"CAST({_quote_ident(tcol)} AS VARCHAR) IN ({vals})")
                applied_filters[t.name].add("territory")

        if date_range and len(date_range) == 2:
            dcol = _find_col(t, ("orderdate", "date"))
            if dcol:
                s_d, e_d = date_range
                clauses.append(
                    f"TRY_CAST({_quote_ident(dcol)} AS DATE) BETWEEN DATE '{s_d}' AND DATE '{e_d}'"
                )
                applied_filters[t.name].add("date")

        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        pq_sql = _quote_path(Path(t.parquet_path))
        con.execute(
            f"CREATE OR REPLACE VIEW {_quote_ident(t.name + '__base')} AS "
            f"SELECT * FROM read_parquet('{pq_sql}'){where_sql}"
        )

    # Phase 2: Propagate dimension filters downstream along active relationships (1 hop, zero cycles)
    propagated: dict[str, list[str]] = {t.name: [] for t in tables}
    for rel in relationships:
        if not rel.active or rel.from_table not in applied_filters or rel.to_table not in applied_filters:
            continue
        missing_dims = applied_filters[rel.to_table] - applied_filters[rel.from_table]
        if missing_dims:
            qfc = _quote_ident(rel.from_column)
            qtc = _quote_ident(rel.to_column)
            qto_base = _quote_ident(rel.to_table + "__base")
            propagated[rel.from_table].append(
                f"CAST({qfc} AS VARCHAR) IN (SELECT CAST({qtc} AS VARCHAR) FROM {qto_base})"
            )

    for t in tables:
        extra = propagated[t.name]
        where_sql = f" WHERE {' AND '.join(extra)}" if extra else ""
        con.execute(
            f"CREATE OR REPLACE VIEW {_quote_ident(t.name)} AS "
            f"SELECT * FROM {_quote_ident(t.name + '__base')}{where_sql}"
        )


# ---------------------------------------------------------------------------
# LLM Semantic Prompt & Power BI Model View Diagram
# ---------------------------------------------------------------------------
def build_schema_prompt(tables: list[TableInfo], relationships: list[Relationship]) -> str:
    lines = ["### Available DuckDB Tables"]
    for t in tables:
        col_desc = ", ".join(
            f'"{c.name}" ({c.dtype}' + (f", e.g. {', '.join(c.samples)}" if c.samples else "") + ")"
            for c in t.columns
        )
        lines.append(f'- Table `{t.name}` ({t.row_count:,} rows): {col_desc}')

    active_rels = [r for r in relationships if r.active]
    lines.append("\n### Active Relationships (Join Graph)")
    if active_rels:
        for r in active_rels:
            lines.append(
                f'- `{r.from_table}`."{r.from_column}" -> `{r.to_table}`."{r.to_column}" '
                f"({r.cardinality}, prefer `{r.join_type}`)"
            )
    else:
        lines.append("- None declared. Query single tables only.")

    lines.append(
        "\n### SQL Rules\n"
        "- Only join tables using the Active Relationships listed above.\n"
        "- Always qualify column names with table aliases and double-quote mixed-case/spaced names.\n"
        "- Prefer LEFT JOIN from the fact/many table to dimension/lookup tables to avoid dropping rows.\n"
        "- Use ONLY SELECT/WITH statements referencing the exact table names above."
    )
    return "\n".join(lines)


def build_graphviz_dot(tables: list[TableInfo], relationships: list[Relationship]) -> str:
    """Return a DOT string rendering a dark-themed Power BI-style Model View diagram."""
    key_cols: dict[str, set[str]] = {t.name: set() for t in tables}
    for r in relationships:
        key_cols.setdefault(r.from_table, set()).add(r.from_column)
        key_cols.setdefault(r.to_table, set()).add(r.to_column)

    lines = [
        "digraph SemanticModel {",
        '  graph [rankdir=LR, bgcolor="transparent", nodesep=0.6, ranksep=1.2, pad=0.25];',
        '  node [shape=plain, fontname="Segoe UI, Arial, sans-serif"];',
        '  edge [fontname="Segoe UI, Arial, sans-serif", fontsize=10];',
    ]

    for t in tables:
        safe_name = html.escape(t.name)
        header = (
            f'<TR><TD BGCOLOR="#1e3a5f" ALIGN="LEFT" CELLPADDING="6">'
            f'<FONT COLOR="#f8fafc"><B>{safe_name}</B></FONT> '
            f'<FONT COLOR="#93c5fd" POINT-SIZE="9">({t.row_count:,})</FONT></TD></TR>'
        )
        # Prioritize key columns first, cap display at 12 rows so cards stay crisp
        ordered_cols = sorted(
            t.columns, key=lambda c: (0 if c.name in key_cols.get(t.name, set()) else 1)
        )
        body_rows = []
        for c in ordered_cols[:12]:
            is_key = c.name in key_cols.get(t.name, set())
            badge = "🔑 " if is_key else ""
            bg = "#172554" if is_key else "#0f172a"
            fg = "#fde68a" if is_key else "#cbd5e1"
            body_rows.append(
                f'<TR><TD BGCOLOR="{bg}" ALIGN="LEFT" CELLPADDING="4" PORT="{html.escape(c.name)}">'
                f'<FONT COLOR="{fg}" POINT-SIZE="9">{badge}{html.escape(c.name)} '
                f'<I COLOR="#64748b">{html.escape(c.dtype)}</I></FONT></TD></TR>'
            )
        if len(ordered_cols) > 12:
            body_rows.append(
                f'<TR><TD BGCOLOR="#0f172a" ALIGN="LEFT" CELLPADDING="3">'
                f'<FONT COLOR="#64748b" POINT-SIZE="8">… +{len(ordered_cols) - 12} more columns</FONT></TD></TR>'
            )
        table_html = (
            '<TABLE BORDER="1" CELLBORDER="0" CELLSPACING="0" COLOR="#334155">'
            + header
            + "".join(body_rows)
            + "</TABLE>"
        )
        lines.append(f'  "{t.name}" [label=<{table_html}>];')

    card_symbols = {
        "many-to-one": ("*", "1"),
        "one-to-many": ("1", "*"),
        "one-to-one": ("1", "1"),
        "many-to-many": ("*", "*"),
    }
    for r in relationships:
        tail_lbl, head_lbl = card_symbols.get(r.cardinality, ("*", "1"))
        color = "#3b82f6" if r.active else "#64748b"
        style = "solid" if r.active else "dashed"
        join_tag = f"{r.from_column} = {r.to_column}"
        lines.append(
            f'  "{r.from_table}" -> "{r.to_table}" '
            f'[color="{color}", style="{style}", penwidth=1.8, '
            f'taillabel="{tail_lbl}", headlabel="{head_lbl}", '
            f'fontcolor="#e2e8f0", label="{html.escape(join_tag)}"];'
        )

    lines.append("}")
    return "\n".join(lines)