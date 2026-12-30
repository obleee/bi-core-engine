from src.engine import ask_question, ask_question_multitable
from src.semantic_model import (
    Relationship,
    build_graphviz_dot,
    detect_relationships,
    get_multitable_filter_options,
    ingest_folder,
    load_model_config,
    register_duckdb_views,
    save_model_config,
)

import json
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px
import streamlit as st

from src.engine import ask_question
from src.ingest import ingest_file

# ---------------------------------------------------------------------------
# Page Config & Custom Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="BI Core Engine",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
      div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 14px 18px;
      }
      .card-title {
        font-size: 0.98rem;
        font-weight: 600;
        margin-bottom: 0.25rem;
      }
      .insight-box {
        background: rgba(59, 130, 246, 0.1);
        border-left: 4px solid #3b82f6;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 0.5rem 0 1rem 0;
        font-size: 0.95rem;
        line-height: 1.5;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

DASHBOARD_FILE = Path("dashboards/default.json")
SAMPLE_PROMPTS = [
    "For each territory key, calculate total units sold and unique orders, ranked highest to lowest.",
    "Show total order quantity by month across 2020, ordered chronologically.",
    "Which top 10 product keys have the highest total order quantity?",
    "Show the percentage share of total units sold for the top 5 territories as a pie chart.",
]

# ---------------------------------------------------------------------------
# Persistence & DuckDB Helpers
# ---------------------------------------------------------------------------
def load_pinned() -> list[dict]:
    if not DASHBOARD_FILE.exists():
        return []
    return json.loads(DASHBOARD_FILE.read_text(encoding="utf-8"))


def save_pinned(items: list[dict]) -> None:
    DASHBOARD_FILE.parent.mkdir(parents=True, exist_ok=True)
    DASHBOARD_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")


def get_filter_options(parquet_path: Path) -> dict:
    """Inspect Parquet schema to surface global filter candidates dynamically."""
    with duckdb.connect() as con:
        con.execute(
            f"CREATE OR REPLACE VIEW dataset AS SELECT * FROM read_parquet('{parquet_path.as_posix()}')"
        )
        cols = [r[0] for r in con.execute("DESCRIBE dataset").fetchall()]
        col_map = {c.lower(): c for c in cols}

        territory_col = next(
            (col_map[k] for k in ("territorykey", "territory_key", "territory") if k in col_map),
            None,
        )
        date_col = next(
            (col_map[k] for k in ("orderdate", "order_date", "date") if k in col_map),
            None,
        )

        territories = []
        if territory_col:
            rows = con.execute(
                f"SELECT DISTINCT {territory_col} FROM dataset WHERE {territory_col} IS NOT NULL ORDER BY 1"
            ).fetchall()
            territories = [str(r[0]) for r in rows]

        date_bounds = None
        if date_col:
            row = con.execute(
                f"SELECT MIN(TRY_CAST({date_col} AS DATE)), MAX(TRY_CAST({date_col} AS DATE)) FROM dataset"
            ).fetchone()
            if row and row[0] and row[1]:
                date_bounds = (row[0], row[1])

        return {
            "territory_col": territory_col,
            "territories": territories,
            "date_col": date_col,
            "date_bounds": date_bounds,
        }


def run_filtered_sql(
    parquet_path: Path,
    sql: str,
    filter_meta: dict,
    selected_territories: list[str],
    date_range: tuple | None,
) -> pd.DataFrame:
    """Executes saved SQL against a filtered view of the Parquet dataset."""
    clauses = []
    if filter_meta["territory_col"] and selected_territories:
        tcol = filter_meta["territory_col"]
        vals = ", ".join(f"'{v}'" for v in selected_territories)
        clauses.append(f"CAST({tcol} AS VARCHAR) IN ({vals})")

    if filter_meta["date_col"] and date_range and len(date_range) == 2:
        dcol = filter_meta["date_col"]
        start_d, end_d = date_range
        clauses.append(f"TRY_CAST({dcol} AS DATE) BETWEEN DATE '{start_d}' AND DATE '{end_d}'")

    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""

    with duckdb.connect() as con:
        con.execute(
            f"CREATE OR REPLACE VIEW dataset AS SELECT * FROM read_parquet('{parquet_path.as_posix()}'){where_sql}"
        )
        return con.execute(sql).df()


def render_chart(plan, df: pd.DataFrame, title: str, key: str = "chart", height: int = 380):
    """Interactive Plotly renderer with manual chart-type override."""
    if df.empty:
        st.warning("No rows match the current filters.")
        return

    if len(df.columns) < 2:
        st.dataframe(df, use_container_width=True)
        return

    spec = getattr(plan, "chart_spec", None) or plan
    detected = str(getattr(spec, "chart_type", "bar") or "bar").lower()
    options = ["bar", "line", "area", "pie", "scatter", "table"]
    default_idx = options.index(detected) if detected in options else 0

    col_ctl, _ = st.columns([2, 6])
    with col_ctl:
        chart_type = st.selectbox(
            "Chart",
            options,
            index=default_idx,
            key=f"{key}_type",
            label_visibility="collapsed",
        )

    x_col = getattr(spec, "x_axis", None) or getattr(spec, "x_column", None)
    y_col = getattr(spec, "y_axis", None) or getattr(spec, "y_column", None)
    if x_col not in df.columns:
        x_col = df.columns[0]
    if y_col not in df.columns:
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        y_col = next((c for c in numeric_cols if c != x_col), df.columns[1])

    plot_df = df.copy()
    if chart_type in {"bar", "pie"} and ("key" in x_col.lower() or "id" in x_col.lower()):
        plot_df[x_col] = plot_df[x_col].astype(str)

    if chart_type == "bar":
        fig = px.bar(plot_df, x=x_col, y=y_col, title=title, text_auto=True)
    elif chart_type == "line":
        fig = px.line(plot_df, x=x_col, y=y_col, title=title, markers=True)
    elif chart_type == "area":
        fig = px.area(plot_df, x=x_col, y=y_col, title=title)
    elif chart_type == "pie":
        fig = px.pie(plot_df, names=x_col, values=y_col, title=title, hole=0.35)
    elif chart_type == "scatter":
        fig = px.scatter(plot_df, x=x_col, y=y_col, title=title, size_max=14)
    else:
        st.dataframe(df, use_container_width=True)
        return

    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=16, r=16, t=48, b=16),
        hovermode="x unified" if chart_type in {"line", "area"} else "closest",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True, key=key)


# ---------------------------------------------------------------------------
# Session State
# ---------------------------------------------------------------------------
if "pinned" not in st.session_state:
    st.session_state.pinned = load_pinned()
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_question" not in st.session_state:
    st.session_state.last_question = ""
if "question_input" not in st.session_state:
    st.session_state.question_input = ""

# ---------------------------------------------------------------------------
# Sidebar: Data Source + Global Filters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("BI Core Engine")
    st.caption("Natural-language analytics powered by DuckDB + Groq")
    st.divider()

    st.subheader("Data Source")
    data_mode = st.radio(
        "Mode",
        ["Folder (Multi-Table)", "Single CSV"],
        horizontal=True,
        key="data_mode",
    )

    if data_mode == "Folder (Multi-Table)":
        folder_str = st.text_input("Dataset folder", value=r"data\adventureworks_clean")
        if (
            st.button("Load Folder & Sync Model", type="primary", use_container_width=True)
            or st.session_state.get("loaded_mode") != "multi"
        ):
            with st.spinner("Ingesting tables & detecting relationships..."):
                folder_path = Path(folder_str)
                tables = ingest_folder(folder_path)
                saved_cfg = load_model_config(folder_path)
                if saved_cfg is not None:
                    rels = saved_cfg.relationships
                else:
                    rels = detect_relationships(tables)
                    save_model_config(folder_path, rels)

                st.session_state.loaded_mode = "multi"
                st.session_state.folder_path = folder_path
                st.session_state.tables = tables
                st.session_state.relationships = rels
                st.session_state.filter_meta = get_multitable_filter_options(tables)
            st.success(f"Loaded {len(tables)} table(s) · {len(rels)} relationship(s)")
    else:
        csv_path_str = st.text_input(
            "CSV path",
            value=r"data\adventureworks\AdventureWorks Sales Data 2022.csv",
        )
        if (
            st.button("Load / Profile Dataset", type="primary", use_container_width=True)
            or st.session_state.get("loaded_mode") != "single"
        ):
            with st.spinner("Ingesting and profiling with DuckDB..."):
                parquet_path, profile = ingest_file(Path(csv_path_str))
                st.session_state.loaded_mode = "single"
                st.session_state.dataset_info = (parquet_path, profile)
                st.session_state.filter_meta = get_filter_options(parquet_path)
            st.success(f"Loaded {profile.row_count:,} rows · {len(profile.columns)} cols")

    st.divider()
    st.subheader("Global Filters")
    filter_meta = st.session_state.get("filter_meta", {})

    selected_territories: list[str] = []
    if filter_meta.get("territories"):
        selected_territories = st.multiselect(
            "Territory",
            options=filter_meta["territories"],
            placeholder="All territories",
        )

    date_range = None
    if filter_meta.get("date_bounds"):
        min_d, max_d = filter_meta["date_bounds"]
        picked = st.date_input(
            "Order Date range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
        )
        if isinstance(picked, tuple) and len(picked) == 2:
            date_range = picked


# ---------------------------------------------------------------------------
# Main Workspace Tabs
# ---------------------------------------------------------------------------
is_multi = st.session_state.get("loaded_mode") == "multi"
total_rows = (
    sum(t.row_count for t in st.session_state.tables)
    if is_multi
    else st.session_state.dataset_info[1].row_count
)

tab_ask, tab_dash, tab_model = st.tabs([
    "Ask & Explore",
    f"Dashboard ({len(st.session_state.pinned)})",
    "Model (Relationships)" if is_multi else "Model",
])

with tab_ask:
    st.subheader("Ask a business question")

    # Quick-fill sample prompt pills
    chip_cols = st.columns(2)
    for i, prompt_text in enumerate(SAMPLE_PROMPTS):
        with chip_cols[i % 2]:
            if st.button(prompt_text, key=f"sample_prompt_{i}", use_container_width=True):
                st.session_state.question_input = prompt_text

    q_col, btn_col = st.columns([5, 1])
    with q_col:
        question = st.text_input(
            "Question",
            key="question_input",
            placeholder="e.g., Which top 10 product keys have the highest total order quantity?",
            label_visibility="collapsed",
        )
    with btn_col:
        run_clicked = st.button("Run", type="primary", use_container_width=True)

    if run_clicked and question.strip():
        with st.spinner("Generating SQL, executing DuckDB, summarizing..."):
            try:
                if is_multi:
                    res = ask_question_multitable(
                        question,
                        st.session_state.tables,
                        st.session_state.relationships,
                        selected_territories=selected_territories,
                        date_range=date_range,
                    )
                else:
                    parquet_path, profile = st.session_state.dataset_info
                    res = ask_question(question, parquet_path, profile)
                st.session_state.last_result = res
                st.session_state.last_question = question
            except Exception as e:
                st.error(f"Error: {e}")

    res = st.session_state.last_result
    if res:
        with st.container(border=True):
            st.markdown(f'<div class="insight-box">{res["insight"]}</div>', unsafe_allow_html=True)

            df = pd.DataFrame(res["rows"], columns=res["columns"])
            render_chart(
                res["plan"],
                df,
                st.session_state.last_question,
                key="ask_preview_chart",
                height=420,
            )

            a_col1, a_col2, _ = st.columns([1.4, 1.4, 4])
            with a_col1:
                if st.button("Pin to Dashboard", type="primary", use_container_width=True):
                    st.session_state.pinned.append(
                        {
                            "title": st.session_state.last_question,
                            "safe_sql": res["safe_sql"],
                            "plan": res["plan"].model_dump(),
                            "insight": res["insight"],
                        }
                    )
                    save_pinned(st.session_state.pinned)
                    st.toast("Pinned to Dashboard!", icon="📌")
                    st.rerun()
            with a_col2:
                st.download_button(
                    "Export CSV",
                    data=df.to_csv(index=False).encode("utf-8"),
                    file_name="bi_core_export.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

            with st.expander("View Generated SQL & Raw Data"):
                st.code(res["safe_sql"], language="sql")
                st.dataframe(df, use_container_width=True)

with tab_dash:
    # Top KPI summary strip
    m1, m2, m3 = st.columns(3)
    m1.metric("Pinned Visuals", len(st.session_state.pinned))
    m2.metric("Dataset Rows", f"{total_rows:,}")
    m3.metric(
        "Active Filters",
        (1 if selected_territories else 0) + (1 if date_range else 0),
    )

    if not st.session_state.pinned:
        st.info(
            "No pinned visuals yet. Run a query in **Ask & Explore** and click **Pin to Dashboard**."
        )
    else:
        cols = st.columns(2)
        for idx, item in enumerate(st.session_state.pinned):
            with cols[idx % 2]:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="card-title">{item["title"]}</div>',
                        unsafe_allow_html=True,
                    )
                    try:
                        if is_multi:
                            with duckdb.connect() as con:
                                register_duckdb_views(
                                    con,
                                    st.session_state.tables,
                                    st.session_state.relationships,
                                    selected_territories=selected_territories,
                                    date_range=date_range,
                                )
                                df_live = con.execute(item["safe_sql"]).df()
                        else:
                            parquet_path, _ = st.session_state.dataset_info
                            df_live = run_filtered_sql(
                                parquet_path,
                                item["safe_sql"],
                                filter_meta,
                                selected_territories,
                                date_range,
                            )

                        plan_obj = type("Plan", (), item["plan"])()
                        render_chart(
                            plan_obj,
                            df_live,
                            "",
                            key=f"pinned_chart_{idx}",
                            height=320,
                        )
                    except Exception as e:
                        st.error(f"Could not refresh visual: {e}")

                    st.caption(item["insight"])
                    f1, f2 = st.columns([4, 1])
                    with f1:
                        with st.expander("SQL"):
                            st.code(item["safe_sql"], language="sql")
                    with f2:
                        if st.button(
                            "Remove",
                            key=f"remove_pinned_{idx}",
                            use_container_width=True,
                        ):
                            st.session_state.pinned.pop(idx)
                            save_pinned(st.session_state.pinned)
                            st.rerun()