"""
Local LLM Lab - Analyst Findings and Verification

역할:
- 조사가 끝난 뒤 LLM이 쓰는 발견(findings) JSON의 스키마와 형식 검사를 담당한다.
- 발견마다 코드가 숫자를 다시 계산해 "확인됨 / 확인 안 됨"을 붙인다(D-004: LLM 말을 그대로 믿지 않는다).

확인 규칙 (모두 만족해야 확인됨):
1. 근거: evidence_query_index가 실제로 실행된 집계 번호이고, 그 집계를 다시 돌렸을 때
   발견의 표가 같고 발견의 열이 그 집계의 쪼갠 열·필터에 있거나(전체면 생략) 결과에 그 값이 있다.
2. 방향과 크기: 코드가 다시 잰 배율(actual)이 주장한 방향(up/down)과 같고 |actual-1| >= 0.2.
   - 건수·합계: 그 조건의 일별 값을 기간 안 합 / 기간 밖 같은 요일 중앙값의 합으로 잰다(빠진 날은 0).
   - 평균: 기간 안 평균 / 기간 밖 평균(합계·건수로 정확히 계산).
3. 숫자: 주장한 배율이 actual의 ±35% 안. 거의 사라진 경우(actual < 0.3)는 주장도 0.5 이하면 맞다고 본다.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from llm_lab.apps.analyst.actions import column_values, normalize_query
from llm_lab.apps.analyst.hints import ADDITIVE_AGGS, DateSpan
from llm_lab.core.aggregate import QueryError, run_query
from llm_lab.core.table import Table, date_column_candidates, parse_date

MAX_FINDINGS = 5
MAX_REPORT_LENGTH = 400
MIN_VERIFIED_EFFECT = 0.2
RATIO_TOLERANCE = 0.35
NEAR_ZERO_RATIO = 0.3
NEAR_ZERO_CLAIM = 0.5
COUNT_WORDS = ("count", "건수", "행 수", "행수", "개수")
FOREIGN_SCRIPT = re.compile(r"[぀-ヿ一-鿿]")
DATE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"

FINDING_FIELDS = ("start_date", "end_date", "table", "column", "value", "metric", "direction", "ratio", "evidence_query_index")

FINDINGS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "findings": {
            "type": "array",
            "maxItems": MAX_FINDINGS,
            "items": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "pattern": DATE_PATTERN},
                    "end_date": {"type": "string", "pattern": DATE_PATTERN},
                    "table": {"type": "string"},
                    "column": {"type": "string"},
                    "value": {"type": "string"},
                    "metric": {"type": "string"},
                    "direction": {"type": "string", "enum": ["up", "down"]},
                    "ratio": {"type": "number"},
                    "evidence_query_index": {"type": "integer"},
                },
                "required": list(FINDING_FIELDS),
            },
        },
        "report": {"type": "string", "maxLength": MAX_REPORT_LENGTH},
    },
    "required": ["findings", "report"],
}


@dataclass
class FindingCheck:
    """Code verification of one LLM finding, plus the daily series used for its chart."""

    number: int
    finding: dict[str, Any]
    verified: bool = False
    status: str = "확인 안 됨"
    reason: str = ""
    actual_ratio: float | None = None
    window_value: float | None = None
    baseline_value: float | None = None
    metric_label: str = ""
    chart_labels: list[str] = field(default_factory=list)
    chart_values: list[float | None] = field(default_factory=list)
    chart_baselines: list[float | None] = field(default_factory=list)
    highlight: tuple[int, int] | None = None


def findings_issues(payload: Any, tables: dict[str, Table], *, executed: dict[int, dict[str, Any]]) -> list[str]:
    """Return Korean format issues for a findings payload; empty means it is well-formed."""
    if not isinstance(payload, dict):
        return ["답은 {\"findings\": [...], \"report\": \"...\"} 형식이어야 합니다."]
    issues: list[str] = []
    report = str(payload.get("report") or "").strip()
    if not report:
        issues.append("report에 비개발자가 읽을 한국어 요약을 쓰세요.")
    elif FOREIGN_SCRIPT.search(report):
        issues.append("report에 한자나 일본 글자가 섞였습니다. 한국어로만 쓰세요.")
    seen: dict[str, int] = {}
    for number, finding in enumerate(payload.get("findings") or [], start=1):
        issues.extend(f"발견 {number}: {issue}" for issue in finding_issues(finding, tables, executed=executed))
        if isinstance(finding, dict):
            key = "|".join(str(finding.get(name)) for name in ("start_date", "end_date", "table", "column", "value", "metric"))
            if key in seen:
                issues.append(f"발견 {number}: 발견 {seen[key]}과 같은 내용입니다. 같은 발견은 한 번만 쓰세요.")
            seen.setdefault(key, number)
    return issues


def finding_issues(finding: Any, tables: dict[str, Table], *, executed: dict[int, dict[str, Any]]) -> list[str]:
    """Return format issues of one finding (not whether it is true)."""
    if not isinstance(finding, dict):
        return ["발견은 JSON 객체여야 합니다."]
    issues: list[str] = []
    start = parse_date(str(finding.get("start_date", "")))
    end = parse_date(str(finding.get("end_date", "")))
    if start is None or end is None:
        issues.append("start_date·end_date는 YYYY-MM-DD여야 합니다.")
    elif start > end:
        issues.append("start_date가 end_date보다 늦습니다.")
    table = tables.get(str(finding.get("table", "")))
    if table is None:
        return issues + [f"표 '{finding.get('table')}'가 없습니다. 있는 표: {', '.join(tables)}"]
    column_name = _clean_column(str(finding.get("column") or ""), table.name)
    value = str(finding.get("value") or "")
    if column_name:
        if column_name in date_column_candidates(table):
            issues.append(f"column에 날짜 열 '{column_name}'을 쓸 수 없습니다. 기간은 start_date·end_date에 쓰고, 표 전체 발견이면 column과 value를 빈 문자열로 두세요.")
        elif not _column_exists(column_name, table, tables):
            issues.append(f"표 '{table.name}'에 열 '{column_name}'이 없습니다. 전체 표에 대한 발견이면 column과 value를 빈 문자열로 두세요.")
        elif value not in column_values(column_name, table, tables):
            issues.append(f"열 '{column_name}'에 값 '{value}'가 없습니다.")
    metric = str(finding.get("metric") or "")
    if not _is_count_metric(metric) and not _is_numeric_column(metric, table):
        issues.append(f"metric은 \"count\" 또는 숫자 열 이름이어야 합니다(지금 '{metric}').")
    ratio = finding.get("ratio")
    if not isinstance(ratio, (int, float)) or ratio < 0:
        issues.append("ratio는 평소 대비 배율(0 이상 숫자, 예: 2배면 2.0, 절반이면 0.5)이어야 합니다.")
    elif (finding.get("direction") == "up" and ratio < 1) or (finding.get("direction") == "down" and ratio > 1):
        issues.append(f"direction({finding.get('direction')})과 ratio({ratio})가 맞지 않습니다. 증가면 1보다 크고 감소면 1보다 작아야 합니다.")
    if finding.get("evidence_query_index") not in executed:
        issues.append(f"evidence_query_index는 실행된 집계 번호 중 하나여야 합니다: {', '.join(f'Q{index}' for index in executed) or '(없음)'}")
    return issues


def verify_finding(
    number: int,
    finding: dict[str, Any],
    tables: dict[str, Table],
    *,
    spans: dict[tuple[str, str], DateSpan],
    executed: dict[int, dict[str, Any]],
) -> FindingCheck:
    """Re-run the evidence and a check query for one finding and judge it."""
    check = FindingCheck(number=number, finding=dict(finding))
    format_problems = finding_issues(finding, tables, executed=executed)
    format_problems = [problem for problem in format_problems if not problem.startswith("evidence_query_index")]
    if format_problems:
        check.status, check.reason = "형식 오류", format_problems[0]
        return check
    table = tables[finding["table"]]
    column_name = _clean_column(str(finding.get("column") or ""), table.name)
    value = str(finding.get("value") or "")
    evidence = executed.get(finding.get("evidence_query_index"))
    date_span = _table_span(table.name, spans, evidence)
    if date_span is None:
        check.status, check.reason = "확인 불가", "이 표에 날짜 열이 없어 기간을 확인할 수 없습니다."
        return check
    start = max(parse_date(finding["start_date"]), date_span.first)
    end = min(parse_date(finding["end_date"]), date_span.last)
    if start > end:
        check.status, check.reason = "기간 오류", f"주장한 기간이 데이터 기간({date_span.first}~{date_span.last}) 밖입니다."
        return check

    agg, measure = _check_aggregation(str(finding.get("metric") or ""), evidence)
    check.metric_label = "건수(하루)" if agg == "count" else f"{measure} {'평균' if agg == 'mean' else '합계(하루)'}"
    filters = {column_name: value} if column_name else {}
    try:
        if agg == "mean":
            _measure_mean(check, table.name, measure, filters, date_span, start, end, tables)
        else:
            _measure_daily(check, table.name, agg, measure, filters, date_span, start, end, tables)
    except QueryError as error:
        check.status, check.reason = "확인 불가", error.user_message
        return check

    actual = check.actual_ratio
    claimed = float(finding["ratio"])
    evidence_problem = _evidence_problem(evidence, table.name, column_name, value, tables)
    if actual is None:
        check.status, check.reason = "확인 불가", "기간 안이나 밖에 비교할 값이 없습니다."
    elif abs(actual - 1) < MIN_VERIFIED_EFFECT:
        check.status, check.reason = "차이 작음", f"코드로 다시 재니 평소의 {actual:.2f}배로, 평소와 크게 다르지 않습니다."
    elif (actual > 1) != (finding["direction"] == "up"):
        check.status, check.reason = "방향 틀림", f"주장은 {finding['direction']}인데 실제는 {actual:.2f}배입니다."
    elif not _ratio_close(claimed, actual):
        check.status, check.reason = "숫자 불일치", f"주장 {claimed:g}배, 코드 확인 {actual:.2f}배."
    elif evidence_problem:
        check.status, check.reason = "근거 불일치", evidence_problem
    else:
        check.verified, check.status = True, "확인됨"
        check.reason = f"코드 확인 {actual:.2f}배(주장 {claimed:g}배)."
    return check


def _measure_daily(
    check: FindingCheck,
    table_name: str,
    agg: str,
    measure: str | None,
    filters: dict[str, str],
    date_span: DateSpan,
    start: date,
    end: date,
    tables: dict[str, Table],
) -> None:
    query = {
        "table": table_name, "measure": measure, "agg": agg, "group_by": [],
        "time": {"column": date_span.column, "grain": "day"}, "filters": filters, "sort": "time", "limit": None,
    }
    result = run_query(query, tables)
    by_day = {str(row["period"]): float(row["value"]) for row in result.rows}
    labels = _day_labels(date_span.first, date_span.last)
    fill = 0.0 if agg in ADDITIVE_AGGS else None
    values = [by_day.get(label, fill) for label in labels]
    inside = [start.isoformat() <= label <= end.isoformat() for label in labels]
    by_weekday: dict[int, list[float]] = {}
    for label, value, is_inside in zip(labels, values, inside):
        if value is not None and not is_inside:
            by_weekday.setdefault(date.fromisoformat(label).weekday(), []).append(value)
    medians = {weekday: statistics.median(items) for weekday, items in by_weekday.items()}
    baselines = [medians.get(date.fromisoformat(label).weekday()) for label in labels]
    window_values = [value for value, is_inside in zip(values, inside) if is_inside and value is not None]
    window_baselines = [baseline for baseline, value, is_inside in zip(baselines, values, inside) if is_inside and value is not None and baseline is not None]
    _set_chart(check, labels, values, baselines, inside)
    if not window_values or not window_baselines or sum(window_baselines) <= 0:
        return
    check.window_value = round(sum(window_values) / len(window_values), 2)
    check.baseline_value = round(sum(window_baselines) / len(window_baselines), 2)
    check.actual_ratio = round(sum(window_values) / sum(window_baselines), 3)


def _measure_mean(
    check: FindingCheck,
    table_name: str,
    measure: str | None,
    filters: dict[str, str],
    date_span: DateSpan,
    start: date,
    end: date,
    tables: dict[str, Table],
) -> None:
    base = {"table": table_name, "measure": measure, "group_by": [], "filters": filters, "sort": "time", "limit": None}
    time_spec = {"column": date_span.column, "grain": "day"}
    # core count는 빈 값도 세므로, 숫자가 있는 행 수는 합계/평균으로 되살린다(평균이 0인 날은 건너뜀).
    daily_sum = run_query({**base, "agg": "sum", "time": time_spec}, tables).rows
    daily_mean = run_query({**base, "agg": "mean", "time": time_spec}, tables).rows
    sums = {str(row["period"]): float(row["value"]) for row in daily_sum}
    means = {str(row["period"]): float(row["value"]) for row in daily_mean}
    labels = _day_labels(date_span.first, date_span.last)
    inside = [start.isoformat() <= label <= end.isoformat() for label in labels]
    inside_sum = inside_count = outside_sum = outside_count = 0.0
    for label, is_inside in zip(labels, inside):
        if label not in sums or label not in means or means[label] == 0:
            continue
        filled_rows = sums[label] / means[label]
        if is_inside:
            inside_sum += sums[label]
            inside_count += filled_rows
        else:
            outside_sum += sums[label]
            outside_count += filled_rows
    values = [means.get(label) for label in labels]
    outside_mean = outside_sum / outside_count if outside_count else None
    _set_chart(check, labels, values, [outside_mean for _ in labels], inside)
    if not inside_count or not outside_mean:
        return
    check.window_value = round(inside_sum / inside_count, 2)
    check.baseline_value = round(outside_mean, 2)
    check.actual_ratio = round(check.window_value / outside_mean, 3)


def _set_chart(check: FindingCheck, labels: list[str], values: list[float | None], baselines: list[float | None], inside: list[bool]) -> None:
    check.chart_labels = labels
    check.chart_values = values
    check.chart_baselines = [round(baseline, 2) if baseline is not None else None for baseline in baselines]
    positions = [index for index, is_inside in enumerate(inside) if is_inside]
    check.highlight = (positions[0], positions[-1]) if positions else None


def _evidence_problem(evidence: dict[str, Any] | None, table_name: str, column_name: str, value: str, tables: dict[str, Table]) -> str:
    if evidence is None:
        return "근거로 든 집계 번호가 실행된 집계가 아닙니다."
    query = normalize_query(evidence)
    if query["table"] != table_name:
        return f"근거 집계는 표 '{query['table']}'를 봤는데 발견은 표 '{table_name}'입니다."
    if not column_name:
        return ""
    if query["filters"].get(column_name) == value:
        return ""
    if column_name in query["group_by"]:
        try:
            rerun = run_query({**query, "limit": None}, tables)
        except QueryError as error:
            return f"근거 집계를 다시 돌릴 수 없습니다: {error.user_message}"
        if any(str(row.get(column_name)) == value for row in rerun.rows):
            return ""
        return f"근거 집계 결과에 {column_name}={value}가 없습니다."
    return f"근거 집계(Q)는 '{column_name}'로 쪼개거나 거르지 않았습니다."


def _check_aggregation(metric: str, evidence: dict[str, Any] | None) -> tuple[str, str | None]:
    if _is_count_metric(metric):
        return "count", None
    if evidence and evidence.get("measure") == metric and evidence.get("agg") == "sum":
        return "sum", metric
    return "mean", metric


def _table_span(table_name: str, spans: dict[tuple[str, str], DateSpan], evidence: dict[str, Any] | None) -> DateSpan | None:
    if evidence and evidence.get("table") == table_name and evidence.get("time"):
        span = spans.get((table_name, evidence["time"].get("column")))
        if span is not None:
            return span
    for (span_table, _), span in spans.items():
        if span_table == table_name:
            return span
    return None


def _ratio_close(claimed: float, actual: float) -> bool:
    if actual < NEAR_ZERO_RATIO:
        return claimed <= NEAR_ZERO_CLAIM
    return abs(claimed / actual - 1) <= RATIO_TOLERANCE


def _day_labels(first: date, last: date) -> list[str]:
    return [(first + timedelta(days=offset)).isoformat() for offset in range((last - first).days + 1)]


def _clean_column(column_name: str, table_name: str) -> str:
    column_name = column_name.strip()
    if column_name.startswith(f"{table_name}."):
        return column_name[len(table_name) + 1:]
    return column_name


def _column_exists(column_name: str, table: Table, tables: dict[str, Table]) -> bool:
    if "." in column_name and column_name.split(".", 1)[0] in tables:
        other_name, other_column = column_name.split(".", 1)
        return other_column in tables[other_name].columns
    return column_name in table.columns


def _is_count_metric(metric: str) -> bool:
    return metric.strip().lower() in COUNT_WORDS


def _is_numeric_column(column_name: str, table: Table) -> bool:
    if column_name not in table.columns:
        return False
    filled = [row[column_name] for row in table.rows[:500] if row[column_name] is not None]
    return bool(filled) and all(isinstance(value, (int, float)) for value in filled)
