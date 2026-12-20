import re
from pathlib import Path
import duckdb
import polars as pl
from src.schemas import ColumnProfile, DatasetProfile


def _to_snake_case(name: str, index: int) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", str(name).strip().lower()).strip("_")
    if not clean or clean.isdigit():
        clean = f"col_{index}"
    return clean


def _detect_header_row(df_raw: pl.DataFrame) -> int:
    """Finds the first row where >= 60% of cells are non-empty text strings."""
    for idx in range(min(15, df_raw.height)):
        row_vals = [v for v in df_raw.row(idx) if v is not None and str(v).strip() != ""]
        if len(row_vals) >= max(2, int(df_raw.width * 0.6)):
            str_cells = sum(1 for v in row_vals if not str(v).replace(".", "").replace("-", "").isdigit())
            if str_cells / len(row_vals) >= 0.6:
                return idx
    return 0


def _clean_string_numerics(df: pl.DataFrame) -> pl.DataFrame:
    """Converts currency/comma strings like '$1,420.50' or '45.2%' into Float64."""
    exprs = []
    for col in df.columns:
        if df[col].dtype == pl.String:
            sample = df[col].drop_nulls().head(50)
            if sample.len() > 0:
                matches = sample.str.contains(r"^[\s$€£₹\-+()]*[0-9,]+(\.[0-9]+)?%?[\s)]*$").sum()
                if matches / sample.len() >= 0.85:
                    cleaned = (
                        pl.col(col)
                        .str.replace_all(r"[$€£₹,%\s]", "")
                        .str.replace_all(r"^\((.*)\)$", "-$1")
                        .cast(pl.Float64, strict=False)
                        .alias(col)
                    )
                    exprs.append(cleaned)
                    continue
        exprs.append(pl.col(col))
    return df.with_columns(exprs)


def ingest_file(file_path: str | Path, output_dir: str | Path = "data/processed") -> tuple[Path, DatasetProfile]:
    file_path = Path(file_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if file_path.suffix.lower() in [".xlsx", ".xls"]:
        df_raw = pl.read_excel(file_path, has_header=False, engine="calamine")
    elif file_path.suffix.lower() == ".csv":
        df_raw = pl.read_csv(file_path, has_header=False, infer_schema_length=0, ignore_errors=True)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")

    df_raw = df_raw.filter(~pl.all_horizontal(pl.all().is_null()))
    df_raw = df_raw[[s.name for s in df_raw if not s.is_null().all()]]

    header_idx = _detect_header_row(df_raw)
    raw_headers = df_raw.row(header_idx)

    seen: dict[str, int] = {}
    clean_headers = []
    for i, h in enumerate(raw_headers):
        base = _to_snake_case(h if h is not None else "", i)
        if base in seen:
            seen[base] += 1
            base = f"{base}_{seen[base]}"
        else:
            seen[base] = 0
        clean_headers.append(base)

    df_data = df_raw.slice(header_idx + 1)
    df_data.columns = clean_headers

    csv_bytes = df_data.write_csv().encode("utf-8")
    df_typed = pl.read_csv(csv_bytes, try_parse_dates=True, ignore_errors=True)
    df_typed = _clean_string_numerics(df_typed)

    parquet_path = out_dir / f"{file_path.stem}.parquet"
    df_typed.write_parquet(parquet_path, compression="zstd")

    profile = profile_parquet(parquet_path)
    profile_path = out_dir / f"{file_path.stem}_profile.json"
    profile_path.write_text(profile.model_dump_json(indent=2))

    return parquet_path, profile


def profile_parquet(parquet_path: Path) -> DatasetProfile:
    con = duckdb.connect(":memory:")
    con.execute(f"CREATE VIEW dataset AS SELECT * FROM '{parquet_path.as_posix()}';")

    row_count = con.execute("SELECT COUNT(*) FROM dataset").fetchone()[0]
    summary_rows = con.execute("SUMMARIZE SELECT * FROM dataset").fetchall()

    columns: list[ColumnProfile] = []
    for row in summary_rows:
        col_name, col_type, min_v, max_v, distinct_cnt, _, _, _, _, _, _, null_pct = row
        samples: list[str] = []

        if "VARCHAR" in col_type.upper() and distinct_cnt <= 25:
            val_rows = con.execute(
                f'SELECT DISTINCT "{col_name}" FROM dataset WHERE "{col_name}" IS NOT NULL LIMIT 25'
            ).fetchall()
            samples = [str(r[0]) for r in val_rows]

        columns.append(
            ColumnProfile(
                name=col_name,
                dtype=col_type,
                null_percentage=round(float(null_pct or 0.0), 2),
                distinct_count=int(distinct_cnt or 0),
                min_value=str(min_v) if min_v is not None else None,
                max_value=str(max_v) if max_v is not None else None,
                sample_values=samples,
            )
        )

    con.close()
    return DatasetProfile(row_count=row_count, columns=columns)