"""
Local LLM Lab - Safe Aggregation Queries

역할:
- LLM이 JSON으로 쓴 "집계 요청"을 검사하고 실행한다. LLM은 계산하지 않고 요청만 쓴다(D-004).
- 대시보드·분석·예측 앱이 함께 쓰는 유일한 데이터 도구다. SQL·임의 코드 실행은 두지 않는다.

집계 요청 형식 (JSON):
    {
      "table": "tickets",
      "measure": "처리시간_분",            // count일 때는 null 가능
      "agg": "mean",                      // count | sum | mean | count_distinct | min | max
      "group_by": ["채널", "agents.팀"],   // "다른표.열"이면 같은 이름 열로 자동 연결
      "time": {"column": "접수일시", "grain": "day"},   // day | week | month, 없으면 null
      "filters": {"채널": "채팅"},          // 같음 조건, 글자로 비교
      "date_from": "2026-08-01", "date_to": "2026-08-31",  // time.column 기준, 둘 다 생략 가능
      "sort": "desc",                     // desc | asc | time
      "limit": 20
    }

결과:
- 행마다 group_by 열 값, time이 있으면 "period", 집계값 "value".
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from llm_lab.core.table import Table, parse_date
from llm_lab.errors import LabError

AGGREGATIONS = ("count", "sum", "mean", "count_distinct", "min", "max")
TIME_GRAINS = ("day", "week", "month")
SORT_ORDERS = ("desc", "asc", "time")
MAX_GROUP_COLUMNS = 3
MAX_LIMIT = 500

QUERY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "table": {"type": "string"},
        "measure": {"type": ["string", "null"]},
        "agg": {"type": "string", "enum": list(AGGREGATIONS)},
        "group_by": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_GROUP_COLUMNS},
        "time": {
            "type": ["object", "null"],
            "properties": {
                "column": {"type": "string"},
                "grain": {"type": "string", "enum": list(TIME_GRAINS)},
            },
            "required": ["column", "grain"],
        },
        "filters": {"type": "object", "additionalProperties": {"type": "string"}},
        "date_from": {"type": ["string", "null"]},
        "date_to": {"type": ["string", "null"]},
        "sort": {"type": "string", "enum": list(SORT_ORDERS)},
        "limit": {"type": ["integer", "null"]},
    },
    "required": ["table", "measure", "agg", "group_by", "time", "filters", "sort"],
}


class QueryError(LabError):
    """Raised when an aggregation request cannot be validated or run."""

    default_message = "집계 요청을 확인해 주세요."


@dataclass(frozen=True)
class QueryResult:
    """Rows produced by one aggregation request."""

    columns: list[str]
    rows: list[dict[str, Any]]
    scanned_rows: int


def validate_query(query: dict[str, Any], tables: dict[str, Table]) -> list[str]:
    """Return Korean issue strings for an aggregation request; empty means it can run."""
    issues: list[str] = []
    if not isinstance(query, dict):
        return ["집계 요청은 JSON 객체여야 합니다."]
    table = tables.get(query.get("table"))
    if table is None:
        return [f"표 '{query.get('table')}'가 없습니다. 있는 표: {', '.join(tables)}"]

    agg = query.get("agg")
    measure = query.get("measure")
    if agg not in AGGREGATIONS:
        issues.append(f"agg는 {AGGREGATIONS} 중 하나여야 합니다.")
    if agg != "count":
        if not measure:
            issues.append(f"agg가 {agg}이면 measure(대상 열)가 필요합니다.")
        else:
            issue = _column_issue(measure, table, tables)
            if issue:
                issues.append(issue)
            elif agg in ("sum", "mean", "min", "max") and not _is_numeric(measure, table, tables):
                issues.append(f"'{measure}'는 숫자 열이 아니라 {agg}를 할 수 없습니다. count나 count_distinct를 쓰세요.")

    group_by = query.get("group_by") or []
    if len(group_by) > MAX_GROUP_COLUMNS:
        issues.append(f"group_by는 최대 {MAX_GROUP_COLUMNS}개입니다.")
    for column_name in group_by:
        issue = _column_issue(column_name, table, tables)
        if issue:
            issues.append(issue)

    time_spec = query.get("time")
    if time_spec:
        column_name = time_spec.get("column")
        issue = _column_issue(column_name, table, tables)
        if issue:
            issues.append(issue)
        elif not _is_date_column(column_name, table):
            issues.append(f"'{column_name}'는 날짜로 읽히지 않아 time.column으로 쓸 수 없습니다.")
        if time_spec.get("grain") not in TIME_GRAINS:
            issues.append(f"time.grain은 {TIME_GRAINS} 중 하나여야 합니다.")
    for key in ("date_from", "date_to"):
        value = query.get(key)
        if value:
            if not time_spec:
                issues.append(f"{key}를 쓰려면 time(날짜 열)이 필요합니다.")
            if parse_date(value) is None:
                issues.append(f"{key}는 YYYY-MM-DD 날짜여야 합니다(지금 {value!r}).")

    for column_name in (query.get("filters") or {}):
        issue = _column_issue(column_name, table, tables)
        if issue:
            issues.append(issue)
    if query.get("sort", "desc") not in SORT_ORDERS:
        issues.append(f"sort는 {SORT_ORDERS} 중 하나여야 합니다.")
    limit = query.get("limit")
    if limit is not None and (not isinstance(limit, int) or not 1 <= limit <= MAX_LIMIT):
        issues.append(f"limit은 1~{MAX_LIMIT} 사이 정수이거나 null이어야 합니다.")
    return issues


def run_query(query: dict[str, Any], tables: dict[str, Table]) -> QueryResult:
    """Validate and execute an aggregation request, or raise QueryError with all issues."""
    issues = validate_query(query, tables)
    if issues:
        raise QueryError("집계 요청에 고칠 곳이 있습니다.\n" + "\n".join(f"- {issue}" for issue in issues))
    table = tables[query["table"]]
    group_by = list(query.get("group_by") or [])
    time_spec = query.get("time")
    filters = {name: str(value) for name, value in (query.get("filters") or {}).items()}
    date_from = parse_date(query["date_from"]) if query.get("date_from") else None
    date_to = parse_date(query["date_to"]) if query.get("date_to") else None
    resolvers = {name: _resolver(name, table, tables) for name in {*group_by, *filters, query.get("measure") or ""} if name}
    time_resolver = _resolver(time_spec["column"], table, tables) if time_spec else None

    buckets: dict[tuple[Any, ...], list[Any]] = {}
    for row in table.rows:
        if any(_as_text(resolvers[name](row)) != expected for name, expected in filters.items()):
            continue
        period = None
        if time_resolver:
            day = parse_date(time_resolver(row))
            if day is None or (date_from and day < date_from) or (date_to and day > date_to):
                continue
            period = _bucket(day, time_spec["grain"])
        key = tuple(resolvers[name](row) for name in group_by) + ((period,) if time_spec else ())
        measure_value = resolvers[query["measure"]](row) if query.get("measure") else None
        buckets.setdefault(key, []).append(measure_value)

    output_columns = group_by + (["period"] if time_spec else []) + ["value"]
    result_rows = []
    for key, values in buckets.items():
        value = _aggregate(query["agg"], values)
        if value is None:
            continue
        result_rows.append(dict(zip(output_columns, [*key, value])))
    result_rows = _sort_rows(result_rows, query.get("sort", "desc"), has_time=bool(time_spec))
    if query.get("limit"):
        result_rows = result_rows[: query["limit"]]
    return QueryResult(columns=output_columns, rows=result_rows, scanned_rows=len(table.rows))


def format_result(result: QueryResult, *, max_rows: int = 15) -> str:
    """Return a short pipe table of a result for an LLM prompt."""
    lines = [" | ".join(result.columns)]
    for row in result.rows[:max_rows]:
        lines.append(" | ".join(_format_cell(row[name]) for name in result.columns))
    if len(result.rows) > max_rows:
        lines.append(f"... (전체 {len(result.rows)}행 중 {max_rows}행만 표시)")
    return "\n".join(lines)


def _column_issue(column_name: Any, table: Table, tables: dict[str, Table]) -> str | None:
    if not isinstance(column_name, str) or not column_name:
        return f"열 이름이 비었습니다({column_name!r})."
    if "." in column_name and column_name.split(".", 1)[0] in tables:
        other_name, other_column = column_name.split(".", 1)
        other = tables[other_name]
        if other_column not in other.columns:
            return f"표 '{other_name}'에 열 '{other_column}'이 없습니다. 있는 열: {', '.join(other.columns)}"
        if not _join_key(table, other):
            return f"표 '{table.name}'와 '{other_name}'에 같은 이름의 연결 열이 없어 '{column_name}'을 쓸 수 없습니다."
        return None
    if column_name not in table.columns:
        return f"표 '{table.name}'에 열 '{column_name}'이 없습니다. 있는 열: {', '.join(table.columns)}"
    return None


def _join_key(table: Table, other: Table) -> str | None:
    for column_name in table.columns:
        if column_name in other.columns:
            values = [row[column_name] for row in other.rows]
            if len(values) == len(set(values)):
                return column_name
    return None


def _resolver(column_name: str, table: Table, tables: dict[str, Table]) -> Any:
    if "." in column_name and column_name.split(".", 1)[0] in tables:
        other_name, other_column = column_name.split(".", 1)
        other = tables[other_name]
        key = _join_key(table, other)
        index = {row[key]: row for row in other.rows}
        return lambda row: (index.get(row.get(key)) or {}).get(other_column)
    return lambda row: row.get(column_name)


def _is_numeric(column_name: str, table: Table, tables: dict[str, Table]) -> bool:
    resolve = _resolver(column_name, table, tables)
    values = [resolve(row) for row in table.rows[:500]]
    filled = [value for value in values if value is not None]
    return bool(filled) and all(isinstance(value, (int, float)) for value in filled)


def _is_date_column(column_name: str, table: Table) -> bool:
    values = [row.get(column_name) for row in table.rows[:200] if row.get(column_name) is not None]
    return bool(values) and all(parse_date(value) is not None for value in values)


def _bucket(day: date, grain: str) -> str:
    if grain == "week":
        return (day - timedelta(days=day.weekday())).isoformat()
    if grain == "month":
        return day.strftime("%Y-%m")
    return day.isoformat()


def _aggregate(agg: str, values: list[Any]) -> float | int | None:
    if agg == "count":
        return len(values)
    filled = [value for value in values if value is not None]
    if agg == "count_distinct":
        return len(set(filled))
    numbers = [value for value in filled if isinstance(value, (int, float))]
    if not numbers:
        return None
    if agg == "sum":
        return round(sum(numbers), 4)
    if agg == "mean":
        return round(statistics.fmean(numbers), 4)
    if agg == "min":
        return min(numbers)
    return max(numbers)


def _sort_rows(rows: list[dict[str, Any]], order: str, *, has_time: bool) -> list[dict[str, Any]]:
    if order == "time" and has_time:
        return sorted(rows, key=lambda row: (row["period"], *[_as_text(value) for key, value in row.items() if key not in ("period", "value")]))
    return sorted(rows, key=lambda row: row["value"], reverse=(order != "asc"))


def _as_text(value: Any) -> str:
    return "" if value is None else str(value)


def _format_cell(value: Any) -> str:
    # 천 단위 쉼표를 넣지 않는다. 숫자 id(예 1007)를 LLM이 "1,007"로 옮겨 적으면 필터가 어긋난다.
    if isinstance(value, float):
        return f"{value:.2f}"
    return _as_text(value) or "(빈 값)"
