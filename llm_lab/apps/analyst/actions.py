"""
Local LLM Lab - Analyst Actions

역할:
- 매 단계 LLM이 돌려주는 짧은 행동 JSON의 스키마와 검사를 담당한다.
  행동은 둘뿐이다: `query`(core 집계 요청 + 한 줄 목적) / `finish`(조사 끝).
- 같은 집계를 다시 요청하는 반복(loop)을 찾아낸다.
- 집계 요청을 사람이 읽는 한국어 한 줄로 요약한다(보고서의 "조사 과정").

중요 정책:
- 집계 형식 검사는 core `validate_query`가 하고, 이 모듈은 앱 수준 검사만 더한다:
  필터 값이 실제 데이터에 있는지, 날짜가 데이터 기간 안인지, 반복인지, 너무 이른 finish인지.
- 반복 판정은 sort·limit을 뺀 나머지(표, 집계, 쪼갠 열 순서 무관, 필터, 기간)가 같으면 같은 집계로 본다.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from llm_lab.apps.analyst.hints import DateSpan
from llm_lab.core.aggregate import QUERY_SCHEMA, validate_query
from llm_lab.core.table import Table, date_column_candidates, parse_date

MIN_QUERIES_BEFORE_FINISH = 2
MAX_PURPOSE_LENGTH = 40
MAX_VALUE_EXAMPLES = 12
MAX_GROUP_VALUES = 200
DUPLICATE_MARK = "이미 Q"
AGG_WORDS = {"count": "건수", "sum": "합계", "mean": "평균", "count_distinct": "서로 다른 값 수", "min": "최솟값", "max": "최댓값"}
GRAIN_WORDS = {"day": "일별", "week": "주별", "month": "월별"}

ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["query", "finish"]},
        "purpose": {"type": "string", "maxLength": MAX_PURPOSE_LENGTH},
        "query": {"anyOf": [QUERY_SCHEMA, {"type": "null"}]},
    },
    "required": ["action", "purpose", "query"],
}


def build_action_schema(tables: dict[str, Table], spans: dict[tuple[str, str], DateSpan]) -> dict[str, Any]:
    """Return ACTION_SCHEMA with table and column names fixed to enums so the model cannot misspell them.

    - 날짜가 있는 표(사실 표)의 열은 이름 그대로, 다른 표의 열은 "표.열"로만 허용한다("팀" 대신 "agents.팀").
    - group_by·filters에는 서로 다른 값이 200개 이하인 열만 허용한다(처리시간으로 쪼개거나 ">=10"을 거는 일을 막음).
    """
    fact_names = {span.table for span in spans.values()} or set(tables)
    plain_columns = list(dict.fromkeys(column for table in tables.values() if table.name in fact_names for column in table.columns))
    joined_columns = [
        f"{other.name}.{column}"
        for table in tables.values() if table.name in {span.table for span in spans.values()}
        for other in tables.values() if other.name != table.name and set(other.columns) & set(table.columns)
        for column in other.columns
    ]
    all_columns = list(dict.fromkeys(plain_columns + joined_columns))
    numeric_columns = [
        column for column in all_columns
        if any(_numeric_in(table, column, tables) for table in tables.values())
    ]
    date_columns = list(dict.fromkeys(span.column for span in spans.values())) or plain_columns
    query_schema = copy.deepcopy(QUERY_SCHEMA)
    properties = query_schema["properties"]
    properties["table"] = {"type": "string", "enum": list(tables)}
    properties["measure"] = {"anyOf": [{"type": "string", "enum": numeric_columns or all_columns}, {"type": "null"}]}
    span_columns = {span.column for span in spans.values()}
    group_columns = [
        column for column in all_columns if column not in span_columns and _distinct_count(column, tables) <= MAX_GROUP_VALUES
    ] or all_columns
    properties["group_by"]["items"] = {"type": "string", "enum": group_columns}
    properties["time"] = {
        "anyOf": [
            {"type": "object", "properties": {"column": {"type": "string", "enum": date_columns}, "grain": properties["time"]["properties"]["grain"]},
             "required": ["column", "grain"]},
            {"type": "null"},
        ]
    }
    properties["filters"] = {
        "type": "object",
        "properties": {column: {"type": "string"} for column in group_columns},
        "additionalProperties": False,
    }
    schema = copy.deepcopy(ACTION_SCHEMA)
    schema["properties"]["query"] = {"anyOf": [query_schema, {"type": "null"}]}
    return schema


def _distinct_count(column_name: str, tables: dict[str, Table]) -> int:
    if "." in column_name and column_name.split(".", 1)[0] in tables:
        other_name, other_column = column_name.split(".", 1)
        return len({row[other_column] for row in tables[other_name].rows})
    return max((len({row[column_name] for row in table.rows}) for table in tables.values() if column_name in table.columns), default=0)


def _numeric_in(table: Table, column_name: str, tables: dict[str, Table]) -> bool:
    if "." in column_name and column_name.split(".", 1)[0] in tables:
        other_name, other_column = column_name.split(".", 1)
        table, column_name = tables[other_name], other_column
    if column_name not in table.columns:
        return False
    filled = [row[column_name] for row in table.rows[:500] if row[column_name] is not None]
    return bool(filled) and all(isinstance(value, (int, float)) for value in filled)


def normalize_query(query: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with every optional key present so logs and loop keys are uniform."""
    normalized = copy.deepcopy(query)
    normalized.setdefault("measure", None)
    normalized.setdefault("group_by", [])
    normalized.setdefault("time", None)
    normalized.setdefault("filters", {})
    normalized.setdefault("date_from", None)
    normalized.setdefault("date_to", None)
    normalized.setdefault("sort", "desc")
    normalized.setdefault("limit", None)
    normalized["filters"] = {str(name): str(value) for name, value in (normalized.get("filters") or {}).items()}
    if normalized.get("agg") == "count":
        normalized["measure"] = None
    return normalized


def query_key(query: dict[str, Any]) -> str:
    """Return a loop-detection key that ignores sort, limit and group_by order."""
    normalized = normalize_query(query)
    key_payload = {
        "table": normalized.get("table"),
        "measure": normalized.get("measure"),
        "agg": normalized.get("agg"),
        "group_by": sorted(str(name) for name in normalized.get("group_by") or []),
        "time": normalized.get("time"),
        "filters": normalized.get("filters"),
        "date_from": normalized.get("date_from") or None,
        "date_to": normalized.get("date_to") or None,
    }
    return json.dumps(key_payload, ensure_ascii=False, sort_keys=True)


def action_issues(
    action: Any,
    tables: dict[str, Table],
    *,
    spans: dict[tuple[str, str], DateSpan],
    executed_keys: dict[str, int],
    queries_run: int,
    unexplored_columns: list[str] | None = None,
) -> list[str]:
    """Return Korean issues for one action; empty means it can be carried out."""
    suggestion = f" 아직 쪼개 보지 않은 열: {', '.join(unexplored_columns)}" if unexplored_columns else ""
    if not isinstance(action, dict):
        return ["답은 JSON 객체 하나여야 합니다."]
    kind = action.get("action")
    if kind not in ("query", "finish"):
        return ["action은 \"query\" 또는 \"finish\"여야 합니다."]
    if not str(action.get("purpose") or "").strip():
        return ["purpose에 이 단계의 목적을 한 줄로 쓰세요."]
    if kind == "finish":
        if queries_run < MIN_QUERIES_BEFORE_FINISH:
            return [f"아직 집계를 {queries_run}번만 했습니다. 최소 {MIN_QUERIES_BEFORE_FINISH}번은 집계한 뒤 finish하세요.{suggestion}"]
        return []
    query = action.get("query")
    if not isinstance(query, dict):
        return ["action이 query이면 query에 집계 요청을 쓰세요."]
    issues = validate_query(normalize_query(query), tables)
    if issues:
        return issues
    issues = filter_value_issues(query, tables) + date_range_issues(query, spans)
    if issues:
        return issues
    previous = executed_keys.get(query_key(query))
    if previous is not None:
        return [f"{DUPLICATE_MARK}{previous}에서 똑같은 집계를 했습니다. 결과는 위에 있습니다. 다른 열로 쪼개거나 기간을 바꾸거나 finish하세요.{suggestion}"]
    return []


def filter_value_issues(query: dict[str, Any], tables: dict[str, Table]) -> list[str]:
    """Return issues for filter values that never occur in the data (e.g. "결제문의" vs "결제")."""
    issues: list[str] = []
    table = tables[query["table"]]
    for column_name, expected in (query.get("filters") or {}).items():
        if column_name in date_column_candidates(table):
            issues.append(
                f"'{column_name}'는 날짜 열이라 filters로 거를 수 없습니다. "
                f"time을 {{\"column\": \"{column_name}\", \"grain\": \"day\"}}로 두고 date_from·date_to(YYYY-MM-DD)를 쓰세요."
            )
            continue
        known = column_values(column_name, table, tables)
        if str(expected) in known:
            continue
        examples = ", ".join(sorted(known)[:MAX_VALUE_EXAMPLES]) if len(known) <= 200 else "(값이 너무 많아 생략)"
        issues.append(f"filters의 '{column_name}' 값 '{expected}'는 데이터에 없습니다. 있는 값: {examples}")
    return issues


def date_range_issues(query: dict[str, Any], spans: dict[tuple[str, str], DateSpan]) -> list[str]:
    """Return issues when date_from/date_to fall outside the data period."""
    time_spec = query.get("time") or None
    if not time_spec:
        return []
    span = spans.get((query["table"], time_spec.get("column")))
    if span is None:
        return []
    issues = []
    for key in ("date_from", "date_to"):
        day = parse_date(query[key]) if query.get(key) else None
        if day is not None and not span.first <= day <= span.last:
            issues.append(f"{key} {query[key]}는 데이터 기간({span.first}~{span.last}) 밖입니다.")
    date_from = parse_date(query["date_from"]) if query.get("date_from") else None
    date_to = parse_date(query["date_to"]) if query.get("date_to") else None
    if date_from and date_to and date_from > date_to:
        issues.append("date_from이 date_to보다 늦습니다.")
    return issues


def column_values(column_name: str, table: Table, tables: dict[str, Table]) -> set[str]:
    """Return the distinct text values of a column, following "other.column" to the other table."""
    if "." in column_name and column_name.split(".", 1)[0] in tables:
        other_name, other_column = column_name.split(".", 1)
        return {str(row[other_column]) for row in tables[other_name].rows if row.get(other_column) is not None}
    return {str(row[column_name]) for row in table.rows if row.get(column_name) is not None}


def is_duplicate_issue(issues: list[str]) -> bool:
    """Return True when the only problem was repeating an earlier query."""
    return len(issues) == 1 and issues[0].startswith(DUPLICATE_MARK)


def describe_query(query: dict[str, Any]) -> str:
    """Return a short Korean description such as "tickets 건수 · 문의유형별 · 일별"."""
    normalized = normalize_query(query)
    agg_word = AGG_WORDS.get(normalized.get("agg"), str(normalized.get("agg")))
    subject = agg_word if normalized.get("agg") == "count" else f"{normalized.get('measure')} {agg_word}"
    parts = [f"{normalized.get('table')} {subject}"]
    if normalized["group_by"]:
        parts.append(", ".join(normalized["group_by"]) + "별")
    if normalized["time"]:
        parts.append(GRAIN_WORDS.get(normalized["time"].get("grain"), "기간별"))
    if normalized["filters"]:
        parts.append(", ".join(f"{name}={value}" for name, value in normalized["filters"].items()))
    if normalized["date_from"] or normalized["date_to"]:
        parts.append(f"{normalized['date_from'] or '처음'}~{normalized['date_to'] or '끝'}")
    return " · ".join(parts)
