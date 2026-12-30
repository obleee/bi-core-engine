from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from src.engine import ask_question
from src.ingest import ingest_file

st.set_page_config(page_title="BI Core Engine", layout="wide")
st.title("BI Core Engine — Interactive Analytics")

# Session state for pinned dashboard visuals
if "pinned" not in st.session_state:
    st.session_state.pinned = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_question" not in st.session_state:
    st.session_state.last_question = ""

def render_chart(plan, df: pd.DataFrame, title: str, key: str = "chart"):
    """Deterministically renders an interactive Plotly chart from the plan and DataFrame."""
    if df.empty or len(df.columns) < 2:
        st.dataframe(df, use_container_width=True)
        return

    # Debug hint (optional — remove once verified)
    spec = getattr(plan, "chart_spec", None) or plan
    chart_type = str(getattr(spec, "chart_type", "") or "").lower()
    x_col = getattr(spec, "x_axis", None) or getattr(spec, "x_column", None)
    y_col = getattr(spec, "y_axis", None) or getattr(spec, "y_column", None)

    # Fall back to first two columns if schema names don't match SQL aliases
    if x_col not in df.columns:
        x_col = df.columns[0]
    if y_col not in df.columns:
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        y_col = next((c for c in numeric_cols if c != x_col), df.columns[1])

    # Default to bar chart when there's a clear label + numeric column
    if chart_type in {"", "table", "none"} and len(df) <= 30:
        chart_type = "bar"

    plot_df = df.copy()
    # Treat ID/key columns as categories so bars don't have weird numeric gaps
    if "key" in x_col.lower() or "id" in x_col.lower():
        plot_df[x_col] = plot_df[x_col].astype(str)

    if chart_type in {"bar", "column"}:
        fig = px.bar(plot_df, x=x_col, y=y_col, title=title, text_auto=True)
    elif chart_type == "line":
        fig = px.line(plot_df, x=x_col, y=y_col, title=title, markers=True)
    elif chart_type == "pie":
        fig = px.pie(plot_df, names=x_col, values=y_col, title=title)
    elif chart_type == "scatter":
        fig = px.scatter(plot_df, x=x_col, y=y_col, title=title)
    else:
        st.dataframe(df, use_container_width=True)
        return

    fig.update_layout(
        template="plotly_dark",  # matches your Streamlit dark theme
        height=420,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    st.plotly_chart(fig, use_container_width=True, key=key)

# Sidebar: dataset loader
with st.sidebar:
    st.header("Data Source")
    csv_path_str = st.text_input(
        "CSV path",
        value=r"data\adventureworks\AdventureWorks Sales Data 2022.csv",
    )
    if st.button("Load / Profile Dataset", type="primary") or "dataset_info" not in st.session_state:
        with st.spinner("Ingesting and profiling with DuckDB..."):
            parquet_path, profile = ingest_file(Path(csv_path_str))
            st.session_state.dataset_info = (parquet_path, profile)
        st.success(f"Loaded {profile.row_count} rows · {len(profile.columns)} cols")

tab_ask, tab_dash = st.tabs(["Ask & Explore", f"Dashboard ({len(st.session_state.pinned)})"])

with tab_ask:
    question = st.text_input(
        "Ask a business question:",
        placeholder="e.g., Which top 10 product keys have the highest total order quantity?",
    )
    if st.button("Run Analysis") and question.strip():
        parquet_path, profile = st.session_state.dataset_info
        with st.spinner("Generating SQL, executing DuckDB, summarizing..."):
            try:
                res = ask_question(question, parquet_path, profile)
                st.session_state.last_result = res
                st.session_state.last_question = question
            except Exception as e:
                st.error(f"Error: {e}")

    res = st.session_state.last_result
    if res:
        st.subheader("Executive Insight")
        st.info(res["insight"])

        df = pd.DataFrame(res["rows"], columns=res["columns"])
        render_chart(
            res["plan"],
            df,
            st.session_state.last_question,
            key="ask_preview_chart",
        )

        col1, col2 = st.columns([1, 5])
        with col1:
            if st.button("Pin to Dashboard"):
                st.session_state.pinned.append({
                    "title": st.session_state.last_question,
                    "plan": res["plan"],
                    "df": df,
                    "insight": res["insight"],
                })
                st.rerun()

        with st.expander("View Generated SQL & Raw Data"):
            st.code(res["safe_sql"], language="sql")
            st.dataframe(df, use_container_width=True)

with tab_dash:
    if not st.session_state.pinned:
        st.caption("No pinned visuals yet. Run a query in 'Ask & Explore' and click 'Pin to Dashboard'.")
    else:
        cols = st.columns(2)
        for idx, item in enumerate(st.session_state.pinned):
            with cols[idx % 2]:
                with st.container(border=True):
                    render_chart(
                        item["plan"],
                        item["df"],
                        item["title"],
                        key=f"pinned_chart_{idx}",
                    )
                    st.caption(item["insight"])