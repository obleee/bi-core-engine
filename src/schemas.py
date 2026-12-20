from typing import Literal, Optional
from pydantic import BaseModel, Field


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    null_percentage: float
    distinct_count: int
    min_value: Optional[str] = None
    max_value: Optional[str] = None
    sample_values: list[str] = Field(default_factory=list)


class DatasetProfile(BaseModel):
    table_name: str = "dataset"
    row_count: int
    columns: list[ColumnProfile]


class ChartSpec(BaseModel):
    chart_type: Literal["bar", "line", "pie", "scatter", "kpi_card", "table"]
    title: str
    x_axis: Optional[str] = Field(None, description="Column name for X-axis or category")
    y_axis: Optional[str] = Field(None, description="Column name for numeric metric")
    series_by: Optional[str] = Field(None, description="Optional column for grouped/stacked series")
    value_format: Literal["currency", "percentage", "number", "text"] = "number"


class AnalyticalPlan(BaseModel):
    thought_process: str = Field(
        description="Step-by-step reasoning mapping user terms to exact column names and filters."
    )
    sql: str = Field(
        description="Valid DuckDB SELECT query against table 'dataset'. Always include LIMIT <= 1000."
    )
    chart_spec: ChartSpec
    caveats: Optional[str] = Field(
        None, description="Any assumptions made (e.g., excluding nulls or ambiguous date ranges)."
    )