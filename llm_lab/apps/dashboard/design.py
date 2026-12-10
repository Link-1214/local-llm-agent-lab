"""
Dashboard - KPI and Chart Design

역할:
- LLM이 KPI 카드 3~4개, 차트 4~6개를 "집계 요청"으로 설계하게 한다.
  LLM이 쓰는 칸은 공통 집계 요청(core/aggregate.py)의 일부(table, measure, agg, group_by, time, filters)이고,
  sort·limit 같은 나머지는 코드가 채운다(답을 짧게 해서 시간을 줄인다).
- 코드가 설계를 검사한다: `validate_query` + 역할 오용(식별자 합계·평균, 날짜가 아닌 시간축 등) + 필터 값 존재.
  고칠 곳은 `ask_json`이 LLM에게 돌려준다.
- 끝내 통과하지 못하면 통과한 항목만 살리고 모자란 만큼 코드 기본 설계로 채운다(출처 "default").

중요 정책:
- 열 이름은 스키마의 enum으로 묶어 없는 열을 지어내지 못하게 한다(D-004). 필터 열 이름과 값은 묶을 수 없어 코드가 검사한다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from llm_lab.core.aggregate import AGGREGATIONS, TIME_GRAINS, validate_query
from llm_lab.core.table import Table
from llm_lab.apps.dashboard.roles import fact_table, role_of

KPI_COUNT = (3, 4)
CHART_COUNT = (4, 6)
MAX_LINE_GROUPS = 12
BAR_LIMIT = 10
MAX_FILTER_VALUES = 50
FOREIGN_SCRIPT = re.compile(r"[぀-ヿ㐀-鿿]")
MONEY_HINTS = ("액", "매출", "amount", "krw", "원", "price", "revenue")

DESIGN_RULES = """대시보드 설계 규칙:
- kpis 3~4개: 숫자 하나로 요약(예: 전체 건수, 평균 처리시간). group_by·time 없음.
- charts 4~6개: type "line"은 날짜 열(time)로 일별·주별 흐름, type "bar"는 group_by 1개로 순위(상위 10개).
- 최소 1개는 line. line의 group_by는 0~1개, 값 종류가 12개 이하인 열만.
- agg: count(행 수, measure는 null), sum·mean·min·max(measure 역할 열만), count_distinct(identifier·dimension 열).
- identifier 열은 합계·평균하지 않습니다. time.column은 date 역할 열만. group_by는 dimension·identifier 열만.
- 날짜 열은 time에만 씁니다(group_by·filters에 넣지 않음).
- 다른 표의 열은 "표.열"로 씁니다(같은 이름 열로 자동 연결).
- filters는 보통 {}입니다. 범주 하나만 따로 볼 때만 {"열": "값"}을 쓰고, 값은 위 예시에 나온 실제 값만 씁니다.
- title은 짧은 한국어. JSON은 줄바꿈·들여쓰기 없이 씁니다."""


@dataclass
class DesignItem:
    """One KPI card or chart with its core query and where it came from."""

    kind: str
    title: str
    query: dict[str, Any]
    chart_type: str = ""
    source: str = "llm"


@dataclass
class Design:
    """A whole dashboard design: KPI cards and charts."""

    kpis: list[DesignItem] = field(default_factory=list)
    charts: list[DesignItem] = field(default_factory=list)

    def to_payload(self) -> dict[str, Any]:
        """Return a JSON-ready spec."""
        return {
            "kpis": [_item_payload(item) for item in self.kpis],
            "charts": [_item_payload(item) for item in self.charts],
        }


def design_from_payload(payload: dict[str, Any]) -> Design:
    """Rebuild a Design from a spec.json payload."""
    return Design(
        kpis=[DesignItem(kind="kpi", title=item["title"], query=item["query"], source=item.get("source", "llm")) for item in payload.get("kpis", [])],
        charts=[
            DesignItem(kind="chart", title=item["title"], query=item["query"], chart_type=item["type"], source=item.get("source", "llm"))
            for item in payload.get("charts", [])
        ],
    )


def query_columns(tables: dict[str, Table]) -> list[str]:
    """Return every column name a query may use: own columns and "other.column" join forms."""
    names: list[str] = []
    for table in tables.values():
        names.extend(name for name in table.columns if name not in names)
    for table in tables.values():
        for other in tables.values():
            if other is not table and join_key(table, other):
                names.extend(f"{other.name}.{name}" for name in other.columns if f"{other.name}.{name}" not in names)
    return names


def join_hints(tables: dict[str, Table]) -> list[str]:
    """Return Korean lines describing which tables can be joined and by which column."""
    hints = []
    for table in tables.values():
        for other in tables.values():
            key = join_key(table, other) if other is not table else None
            if key and len(table.rows) >= len(other.rows):
                hints.append(f"- {table.name}에서 {other.name}의 열은 \"{other.name}.열\"로 씁니다({key}로 연결).")
    return hints


def design_schema(tables: dict[str, Table], *, kpi_count: tuple[int, int] = KPI_COUNT, chart_count: tuple[int, int] = CHART_COUNT) -> dict[str, Any]:
    """Return the JSON schema for a dashboard design answer."""
    columns = query_columns(tables)
    base_properties = {
        "title": {"type": "string", "maxLength": 24},
        "table": {"type": "string", "enum": list(tables)},
        "measure": {"enum": [*columns, None]},
        "agg": {"type": "string", "enum": list(AGGREGATIONS)},
    }
    filters_schema = {"type": "object", "additionalProperties": {"type": "string"}, "maxProperties": 2}
    kpi_schema = {
        "type": "object",
        "properties": {**base_properties, "filters": filters_schema},
        "required": ["title", "table", "measure", "agg", "filters"],
        "additionalProperties": False,
    }
    chart_schema = {
        "type": "object",
        "properties": {
            **base_properties,
            "type": {"type": "string", "enum": ["line", "bar"]},
            "group_by": {"type": "array", "items": {"type": "string", "enum": columns}, "maxItems": 1},
            "time": {
                "anyOf": [
                    {"type": "null"},
                    {
                        "type": "object",
                        "properties": {
                            "column": {"type": "string", "enum": columns},
                            "grain": {"type": "string", "enum": list(TIME_GRAINS)},
                        },
                        "required": ["column", "grain"],
                        "additionalProperties": False,
                    },
                ]
            },
            "filters": filters_schema,
        },
        "required": ["title", "type", "table", "measure", "agg", "group_by", "time", "filters"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "kpis": {"type": "array", "items": kpi_schema, "minItems": kpi_count[0], "maxItems": kpi_count[1]},
            "charts": {"type": "array", "items": chart_schema, "minItems": chart_count[0], "maxItems": chart_count[1]},
        },
        "required": ["kpis", "charts"],
        "additionalProperties": False,
    }


def design_task_text(tables: dict[str, Table], roles: dict[str, str]) -> str:
    """Return the user instruction for the design step (roles and join hints included)."""
    role_lines = []
    for table in tables.values():
        pairs = ", ".join(f"{name}={roles.get(f'{table.name}.{name}', '?')}" for name in table.columns)
        role_lines.append(f"- {table.name}: {pairs}")
    hints = join_hints(tables)
    return "\n".join(
        [
            "정해진 열 역할:",
            *role_lines,
            *(["표 연결:", *hints] if hints else []),
            "",
            DESIGN_RULES,
            "",
            "이 데이터로 대시보드를 설계해 JSON으로 답하세요.",
        ]
    )


def to_core_query(raw_item: dict[str, Any], *, kind: str) -> dict[str, Any]:
    """Fill the parts of the core query format that the LLM does not write."""
    chart_type = raw_item.get("type", "")
    time_spec = raw_item.get("time") if kind == "chart" else None
    return {
        "table": raw_item.get("table"),
        "measure": None if raw_item.get("agg") == "count" else raw_item.get("measure"),
        "agg": raw_item.get("agg"),
        "group_by": list(raw_item.get("group_by") or []) if kind == "chart" else [],
        "time": time_spec,
        "filters": {str(name): str(value) for name, value in (raw_item.get("filters") or {}).items()},
        "date_from": None,
        "date_to": None,
        "sort": "time" if chart_type == "line" else "desc",
        "limit": BAR_LIMIT if chart_type == "bar" else None,
    }


def items_from_answer(data: Any) -> list[DesignItem]:
    """Convert a raw design answer to DesignItems (no validation)."""
    if not isinstance(data, dict):
        return []
    items = []
    for raw_item in data.get("kpis") or []:
        if isinstance(raw_item, dict):
            items.append(DesignItem(kind="kpi", title=str(raw_item.get("title", "")), query=to_core_query(raw_item, kind="kpi")))
    for raw_item in data.get("charts") or []:
        if isinstance(raw_item, dict):
            items.append(
                DesignItem(
                    kind="chart",
                    title=str(raw_item.get("title", "")),
                    query=to_core_query(raw_item, kind="chart"),
                    chart_type=str(raw_item.get("type", "")),
                )
            )
    return items


def item_issues(item: DesignItem, tables: dict[str, Table], roles: dict[str, str]) -> list[str]:
    """Return Korean issues of one KPI or chart: core validation plus role misuse."""
    query = item.query
    issues = list(validate_query(query, tables))
    table = tables.get(query.get("table"))
    if table is None:
        return issues
    table_name = table.name
    agg = query.get("agg")
    measure = query.get("measure")
    if not item.title.strip():
        issues.append("title이 비었습니다.")
    if FOREIGN_SCRIPT.search(item.title):
        issues.append(f"title '{item.title}'에 한자·일본 글자가 있습니다. 한국어로만 쓰세요.")
    if measure and agg in ("sum", "mean", "min", "max"):
        role = role_of(measure, table_name, roles)
        if role != "measure":
            issues.append(f"'{measure}'는 {role} 역할이라 {agg}를 하면 안 됩니다. count나 count_distinct를 쓰세요.")
    if measure and agg == "count_distinct" and role_of(measure, table_name, roles) not in ("identifier", "dimension"):
        issues.append(f"count_distinct는 identifier·dimension 열에만 씁니다('{measure}'는 아님).")
    time_spec = query.get("time")
    if time_spec and role_of(time_spec.get("column", ""), table_name, roles) != "date":
        issues.append(f"time.column '{time_spec.get('column')}'은 date 역할이 아닙니다. date 역할 열을 쓰세요.")
    for column_name in query.get("group_by") or []:
        role = role_of(column_name, table_name, roles)
        if role == "date":
            issues.append(f"group_by에 날짜 열 '{column_name}'을 넣지 마세요. 날짜는 time에만 쓰고 group_by는 []로 두세요.")
        elif role not in ("dimension", "identifier"):
            issues.append(f"group_by '{column_name}'은 {role} 역할이라 묶을 수 없습니다. dimension·identifier 열만 씁니다.")
    if item.kind == "chart":
        if item.chart_type == "line":
            if not time_spec:
                issues.append("type line에는 time(날짜 열)이 필요합니다. 순위라면 type bar를 쓰세요.")
            for column_name in query.get("group_by") or []:
                distinct = _distinct_count(column_name, table, tables)
                if distinct > MAX_LINE_GROUPS and role_of(column_name, table_name, roles) != "date":
                    issues.append(f"line의 group_by '{column_name}'은 값이 {distinct}종이라 선이 너무 많습니다. 12종 이하 열을 쓰거나 빼세요.")
        elif item.chart_type == "bar":
            if time_spec:
                issues.append("type bar에는 time을 쓰지 않습니다(null). 흐름이라면 type line을 쓰세요.")
            if not query.get("group_by"):
                issues.append("type bar에는 group_by 열 1개가 필요합니다.")
    for column_name, expected in (query.get("filters") or {}).items():
        if column_name in (query.get("group_by") or []):
            issues.append(f"'{column_name}'로 묶으면서 같은 열을 '{expected}'로 필터하면 계열이 하나만 남습니다. filters에서 빼세요.")
        known_values = _distinct_values(column_name, table, tables)
        if role_of(column_name, table_name, roles) == "date":
            issues.append(f"filters에 날짜 열 '{column_name}'을 쓰지 마세요. filters에서 빼세요.")
        elif known_values is not None and len(known_values) > MAX_FILTER_VALUES and expected not in known_values:
            issues.append(f"filters의 '{column_name}'은 값이 {len(known_values)}종인 열이라 필터로 쓰지 마세요. filters에서 빼세요.")
        elif known_values is not None and expected not in known_values:
            examples = ", ".join(sorted(known_values)[:8])
            issues.append(f"filters의 '{column_name}'에 값 '{expected}'가 없습니다. 있는 값 예: {examples}")
    return issues


def design_issues(data: Any, tables: dict[str, Table], roles: dict[str, str]) -> list[str]:
    """Return all issues of a design answer, each prefixed with its item label."""
    if not isinstance(data, dict):
        return ["JSON 객체로 답하세요."]
    items = items_from_answer(data)
    # 같은 지적이 여러 항목에 반복되면 한 줄로 묶는다. 되돌려 주는 글이 짧아야 작은 모델이 덜 헤맨다.
    labels_by_issue: dict[str, list[str]] = {}
    for label, item in _labeled(items):
        for issue in item_issues(item, tables, roles):
            labels_by_issue.setdefault(issue, []).append(label)
    issues = [f"{', '.join(labels)}: {issue}" for issue, labels in labels_by_issue.items()]
    issues.extend(_whole_design_issues(items, tables, roles))
    return issues


def salvage_design(data: Any, tables: dict[str, Table], roles: dict[str, str]) -> tuple[Design, int]:
    """Keep valid items of a failed answer and top up with defaults; return design and number of defaults added."""
    design = Design()
    seen: set[str] = set()
    for item in items_from_answer(data):
        if item_issues(item, tables, roles) or _query_key(item) in seen:
            continue
        seen.add(_query_key(item))
        target = design.kpis if item.kind == "kpi" else design.charts
        maximum = KPI_COUNT[1] if item.kind == "kpi" else CHART_COUNT[1]
        if len(target) < maximum:
            target.append(item)
    defaults = default_design(tables, roles)
    added = 0
    has_line = any(item.chart_type == "line" for item in design.charts)
    if not has_line and _date_column(tables, roles):
        first_line = next(item for item in defaults.charts if item.chart_type == "line")
        if len(design.charts) >= CHART_COUNT[1]:
            design.charts.pop()
        design.charts.insert(0, first_line)
        seen.add(_query_key(first_line))
        added += 1
    for default_item, target, minimum in [
        *((item, design.kpis, KPI_COUNT[0]) for item in defaults.kpis),
        *((item, design.charts, CHART_COUNT[0]) for item in defaults.charts),
    ]:
        if len(target) < minimum and _query_key(default_item) not in seen:
            target.append(default_item)
            seen.add(_query_key(default_item))
            added += 1
    return design, added


def default_design(tables: dict[str, Table], roles: dict[str, str]) -> Design:
    """Return a code-made design from roles (used for fallbacks)."""
    table = fact_table(tables)
    name = table.name
    date_column = _date_column(tables, roles)
    measures = [column for column in table.columns if roles.get(f"{name}.{column}") == "measure"]
    dimensions = [
        column
        for column in table.columns
        if roles.get(f"{name}.{column}") == "dimension" and _distinct_count(column, table, tables) <= MAX_LINE_GROUPS
    ]
    design = Design()

    def kpi(title: str, agg: str, measure: str | None) -> None:
        raw = {"table": name, "measure": measure, "agg": agg, "filters": {}}
        design.kpis.append(DesignItem(kind="kpi", title=title, query=to_core_query(raw, kind="kpi"), source="default"))

    def chart(title: str, chart_type: str, agg: str, measure: str | None, group: str | None) -> None:
        raw = {
            "table": name,
            "type": chart_type,
            "measure": measure,
            "agg": agg,
            "group_by": [group] if group else [],
            "time": {"column": date_column, "grain": "day"} if chart_type == "line" else None,
            "filters": {},
        }
        design.charts.append(
            DesignItem(kind="chart", title=title, query=to_core_query(raw, kind="chart"), chart_type=chart_type, source="default")
        )

    kpi("전체 건수", "count", None)
    for measure in measures[:3]:
        if any(hint in measure.lower() for hint in MONEY_HINTS):
            kpi(f"{measure} 합계", "sum", measure)
        else:
            kpi(f"평균 {measure}", "mean", measure)
    if len(design.kpis) < KPI_COUNT[0] and dimensions:
        kpi(f"{dimensions[0]} 종류 수", "count_distinct", dimensions[0])
    if date_column:
        chart("일별 건수", "line", "count", None, None)
        if dimensions:
            chart(f"일별 건수 · {dimensions[0]}별", "line", "count", None, dimensions[0])
        if measures:
            chart(f"일별 평균 {measures[0]}", "line", "mean", measures[0], None)
    for dimension in dimensions:
        if len(design.charts) >= CHART_COUNT[1] - 1:
            break
        chart(f"{dimension}별 건수", "bar", "count", None, dimension)
    if measures and dimensions:
        chart(f"{dimensions[0]}별 평균 {measures[0]}", "bar", "mean", measures[0], dimensions[0])
    design.kpis = design.kpis[: KPI_COUNT[1]]
    design.charts = design.charts[: CHART_COUNT[1]]
    return design


def join_key(table: Table, other: Table) -> str | None:
    """Return the shared column that uniquely identifies rows of other (same rule as core aggregate)."""
    for column_name in table.columns:
        if column_name in other.columns:
            values = [row[column_name] for row in other.rows]
            if len(values) == len(set(values)):
                return column_name
    return None


def _whole_design_issues(items: list[DesignItem], tables: dict[str, Table], roles: dict[str, str]) -> list[str]:
    issues = []
    kpis = [item for item in items if item.kind == "kpi"]
    charts = [item for item in items if item.kind == "chart"]
    if not KPI_COUNT[0] <= len(kpis) <= KPI_COUNT[1]:
        issues.append(f"kpis는 {KPI_COUNT[0]}~{KPI_COUNT[1]}개여야 합니다(지금 {len(kpis)}개).")
    if not CHART_COUNT[0] <= len(charts) <= CHART_COUNT[1]:
        issues.append(f"charts는 {CHART_COUNT[0]}~{CHART_COUNT[1]}개여야 합니다(지금 {len(charts)}개).")
    if _date_column(tables, roles) and not any(item.chart_type == "line" for item in charts):
        issues.append("line 차트가 최소 1개 필요합니다(날짜 열로 흐름 보기).")
    keys = [_query_key(item) for item in items]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        issues.append(f"같은 집계를 두 번 썼습니다({len(duplicates)}건). 다른 열이나 다른 집계로 바꾸세요.")
    return issues


def _labeled(items: list[DesignItem]) -> list[tuple[str, DesignItem]]:
    labeled = []
    kpi_number = chart_number = 0
    for item in items:
        if item.kind == "kpi":
            kpi_number += 1
            labeled.append((f"KPI {kpi_number}", item))
        else:
            chart_number += 1
            labeled.append((f"차트 {chart_number}", item))
    return labeled


def _query_key(item: DesignItem) -> str:
    query = item.query
    return repr((item.kind, item.chart_type, query.get("table"), query.get("measure"), query.get("agg"), query.get("group_by"), query.get("time"), sorted((query.get("filters") or {}).items())))


def _date_column(tables: dict[str, Table], roles: dict[str, str]) -> str | None:
    table = fact_table(tables)
    for column_name in table.columns:
        if roles.get(f"{table.name}.{column_name}") == "date":
            return column_name
    return None


def _column_values(column_name: str, table: Table, tables: dict[str, Table]) -> list[Any] | None:
    if column_name in table.columns:
        return [row[column_name] for row in table.rows]
    if "." in column_name and column_name.split(".", 1)[0] in tables:
        other_name, other_column = column_name.split(".", 1)
        other = tables[other_name]
        if other_column in other.columns:
            return [row[other_column] for row in other.rows]
    return None


def _distinct_values(column_name: str, table: Table, tables: dict[str, Table]) -> set[str] | None:
    values = _column_values(column_name, table, tables)
    if values is None:
        return None
    return {str(value) for value in values if value is not None}


def _distinct_count(column_name: str, table: Table, tables: dict[str, Table]) -> int:
    values = _distinct_values(column_name, table, tables)
    return len(values) if values is not None else 0


def _item_payload(item: DesignItem) -> dict[str, Any]:
    payload: dict[str, Any] = {"title": item.title, "source": item.source, "query": item.query}
    if item.kind == "chart":
        payload["type"] = item.chart_type
    return payload
