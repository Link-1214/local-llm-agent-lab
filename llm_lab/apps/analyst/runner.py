"""
Local LLM Lab - Analyst Runner (도구 사용 반복)

역할:
- 질문 → [LLM이 집계 1개 고름 → 코드가 검사·실행·요약·힌트] × 최대 N단계 → LLM이 발견 JSON·보고서 작성
  → 코드가 발견마다 숫자를 다시 계산해 확인 → report.md / report.html / result.json.

코드 도움 수준 (HELP_LEVELS, 작동과 실패를 가르는 주된 장치):
- 0 `도구만`: 집계 형식·필터 값 검사와 결과 표(최대 10행)만 준다. 어디가 튀었는지는 LLM이 표에서 찾아야 한다.
- 1 `힌트`(기본): 행동 JSON 스키마의 표·열 이름을 실제 이름 목록(enum)으로 묶어 오타를 원천 차단하고,
  반복·너무 이른 finish를 돌려보낼 때 "아직 쪼개 보지 않은 열"을 함께 알려 주고,
  결과마다 코드가 "평소와 다른 구간" 최대 3개를 계산해 붙이고(hints.py),
  그 단서를 메모장에 모아 마지막 발견 작성 때 한 번에 다시 보여 준다. 조사 요령 5줄도 지시문에 넣는다.
- 2 `훑어보기`: 1에 더해, 시작 전에 코드가 범주 열별 일별 건수·숫자 열 평균을 모두 훑어 후보 6개를 지시문에 넣는다.
  사실상 코드가 찾고 LLM은 확인·정리만 한다(비교 시연용).

중요 정책:
- 메시지 앞부분(지시문 → 단계별 요청·결과)은 한 번 보낸 뒤 바꾸지 않는다. 서버가 입력을 재사용해
  단계마다 다시 읽는 시간이 들지 않는다(00_speed.md). 메모장 전체는 마지막에 한 번만 보낸다.
- 같은 집계를 다시 고르면 고칠 기회를 주고(ask_json), 그래도 반복하면 "반복"으로 기록하고 건너뛴다.
  반복 2번 또는 연속 실패 2번이면 조사를 멈추고 그때까지의 결과로 발견을 쓰게 한다.
- 이 모듈은 answer/를 읽지 않는다. 채점은 score.py가 따로 한다.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from llm_lab.apps.analyst.actions import (
    ACTION_SCHEMA,
    action_issues,
    build_action_schema,
    describe_query,
    is_duplicate_issue,
    normalize_query,
    query_key,
)
from llm_lab.apps.analyst.findings import FINDINGS_SCHEMA, FindingCheck, findings_issues, verify_finding
from llm_lab.apps.analyst.hints import (
    DateSpan,
    Deviation,
    describe_deviation,
    describe_shift,
    find_date_spans,
    group_shifts,
    series_deviations,
)
from llm_lab.apps.analyst.report import write_report
from llm_lab.core.agent import RunLog, ask_json, write_json
from llm_lab.core.aggregate import AGGREGATIONS, QueryError, QueryResult, format_result, run_query
from llm_lab.core.llm import LocalLLM
from llm_lab.core.table import Table, load_input_folder, parse_date, profile_dataset

DEFAULT_QUESTION = "이 데이터에서 평소와 다른 일이 있었나요? 언제, 무엇이, 얼마나 달랐는지 찾아 주세요."
HELP_LEVELS = {0: "도구만", 1: "힌트", 2: "훑어보기"}
DEFAULT_HELP_LEVEL = 1
DEFAULT_MAX_STEPS = 8
MAX_LOOP_STEPS = 2
MAX_CONSECUTIVE_FAILURES = 2
SHOWN_ROWS = 10
HINTS_PER_RESULT = 3
PRESCAN_CANDIDATES = 6
PRESCAN_MAX_GROUPS = 60
NOTEBOOK_LIMIT = 10
ACTION_MAX_TOKENS = 320
FINDINGS_MAX_TOKENS = 1000


@dataclass
class StepRecord:
    """What happened at one step of the loop."""

    number: int
    action: str = ""
    purpose: str = ""
    query: dict[str, Any] | None = None
    description: str = ""
    status: str = ""
    issues: list[str] = field(default_factory=list)
    attempts: int = 0
    row_count: int = 0
    shown: str = ""
    hints: list[str] = field(default_factory=list)
    seconds: float = 0.0


@dataclass
class AnalystRun:
    """In-memory state of one analysis run."""

    tables: dict[str, Table]
    spans: dict[tuple[str, str], DateSpan]
    question: str
    help_level: int
    max_steps: int
    steps: list[StepRecord] = field(default_factory=list)
    executed: dict[int, dict[str, Any]] = field(default_factory=dict)
    executed_keys: dict[str, int] = field(default_factory=dict)
    notebook: list[dict[str, Any]] = field(default_factory=list)
    prescan: list[str] = field(default_factory=list)
    action_schema: dict[str, Any] = field(default_factory=lambda: ACTION_SCHEMA)
    group_columns: list[str] = field(default_factory=list)
    loop_attempts: int = 0
    stop_reason: str = ""


def run_analysis(
    dataset_dir: Path,
    *,
    llm: LocalLLM,
    log: RunLog,
    question: str = DEFAULT_QUESTION,
    max_steps: int = DEFAULT_MAX_STEPS,
    help_level: int = DEFAULT_HELP_LEVEL,
) -> dict[str, Any]:
    """Run the whole analysis loop and write report.md, report.html and result.json into log.dir."""
    tables = load_input_folder(dataset_dir)
    run = AnalystRun(tables=tables, spans=find_date_spans(tables), question=question, help_level=help_level, max_steps=max_steps)
    if help_level >= 1:
        run.action_schema = build_action_schema(tables, run.spans)
        run.group_columns = _fact_group_columns(tables, run.spans)
    log.record("setup", tables={name: len(table.rows) for name, table in tables.items()}, help_level=help_level, max_steps=max_steps)
    if help_level >= 2:
        started = time.perf_counter()
        run.prescan = prescan_candidates(tables, run.spans)
        log.record("prescan", seconds=round(time.perf_counter() - started, 2), candidates=run.prescan)

    history: list[dict[str, str]] = [{"role": "system", "content": build_system_prompt(run)}]
    pending = f"단계 1/{max_steps}. 첫 집계를 고르세요."
    consecutive_failures = 0
    loop_steps = 0
    for number in range(1, max_steps + 1):
        step, assistant_text, next_text = _run_step(run, number, llm=llm, log=log, history=history, pending=pending)
        run.steps.append(step)
        history = history + [{"role": "user", "content": pending}, {"role": "assistant", "content": assistant_text}]
        pending = next_text
        if step.status == "finish":
            run.stop_reason = "LLM이 조사를 마침(finish)"
            break
        if step.status == "loop":
            loop_steps += 1
        consecutive_failures = consecutive_failures + 1 if step.status != "ran" else 0
        if loop_steps >= MAX_LOOP_STEPS:
            run.stop_reason = f"같은 집계를 {loop_steps}번 반복해 멈춤"
            break
        if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            run.stop_reason = f"연속 {consecutive_failures}번 실행할 수 있는 집계를 내지 못해 멈춤"
            break
        if number < max_steps:
            pending += f"\n단계 {number + 1}/{max_steps}. 다음 집계를 고르거나, 충분하면 finish하세요."
    if not run.stop_reason:
        run.stop_reason = f"단계 상한({max_steps})에 도달"
    log.record("loop_end", reason=run.stop_reason, queries=len(run.executed), loop_attempts=run.loop_attempts)

    findings_payload, findings_meta = _ask_findings(run, llm=llm, log=log, history=history, pending=pending)
    checks = [
        verify_finding(index, finding, tables, spans=run.spans, executed=run.executed)
        for index, finding in enumerate(findings_payload.get("findings") or [], start=1)
        if isinstance(finding, dict)
    ]
    log.record("verify", results=[{"number": check.number, "status": check.status, "reason": check.reason} for check in checks])

    result = build_result(run, log=log, dataset_name=dataset_dir.name, findings_payload=findings_payload, findings_meta=findings_meta, checks=checks)
    write_json(log.dir / "result.json", result)
    write_report(log.dir, result, checks)
    log.record("run_end", **log.summary())
    return result


def build_system_prompt(run: AnalystRun) -> str:
    """Return the fixed system prompt (kept identical for the whole run so the server can reuse it)."""
    span_lines = "\n".join(
        f"- {span.table}.{span.column}: {span.first}~{span.last} ({span.days}일)" for span in run.spans.values()
    ) or "- (날짜로 읽히는 열 없음)"
    sections = [
        "당신은 데이터 분석 에이전트입니다. 질문에 답하려고 집계를 한 번에 하나씩 요청합니다. "
        "계산은 코드가 하고, 당신은 무엇을 볼지만 고릅니다.",
        f"[질문]\n{run.question}",
        f"[데이터]\n{profile_dataset(run.tables)}\n날짜 열:\n{span_lines}",
        "[집계 요청 query 형식]\n"
        '{"table": 표, "measure": 숫자 열 또는 null, "agg": "' + "|".join(AGGREGATIONS) + '", '
        '"group_by": [쪼갤 열, 최대 3개], "time": {"column": 날짜 열, "grain": "day|week|month"} 또는 null, '
        '"filters": {열: "값"}, "date_from": "YYYY-MM-DD" 또는 null, "date_to": "YYYY-MM-DD" 또는 null, '
        '"sort": "desc|asc|time", "limit": 숫자 또는 null}\n'
        '- 다른 표의 열은 "표.열"로 씁니다(같은 이름 열로 자동 연결).\n'
        "- 건수는 agg count, measure null. ID·번호 열은 더하거나 평균 내지 않습니다.",
    ]
    if run.help_level >= 1:
        sections.append(
            "[요령]\n"
            "1. 먼저 전체 건수를 일별(time day)로 봅니다.\n"
            "2. 범주 열로 group_by하고 time day로 쪼개 어느 값에서 달라졌는지 봅니다.\n"
            "3. 숫자 열은 agg mean, time week로 보고, 사람·지점·상품 같은 열로 group_by합니다.\n"
            "4. 결과 뒤 [코드 힌트]는 코드가 계산한 '평소와 다른 구간'입니다. 힌트를 보고 다음 집계를 고릅니다.\n"
            "5. 같은 집계를 반복하지 않습니다. 할 만큼 했으면 finish합니다."
        )
    if run.prescan:
        sections.append("[코드가 미리 훑어본 후보] 직접 집계해 확인하세요.\n" + "\n".join(run.prescan))
    sections.append(
        "[답 형식] 한 줄 JSON 하나만 씁니다.\n"
        '{"action":"query","purpose":"이 집계로 확인할 것 한 줄","query":{...}}\n'
        '또는 {"action":"finish","purpose":"마치는 이유 한 줄","query":null}'
    )
    return "\n\n".join(sections)


def prescan_candidates(tables: dict[str, Table], spans: dict[tuple[str, str], DateSpan]) -> list[str]:
    """Scan every category-by-day count and numeric mean with code and return the top candidate lines."""
    found: list[tuple[Deviation, str]] = []
    seen_tables: set[str] = set()
    for (table_name, column_name), span in spans.items():
        if table_name in seen_tables:
            continue
        seen_tables.add(table_name)
        table = tables[table_name]
        group_columns, measure_columns = _scan_columns(table, exclude=column_name)
        time_day = {"column": column_name, "grain": "day"}
        queries = [{"table": table_name, "measure": None, "agg": "count", "group_by": [], "time": time_day, "filters": {}, "sort": "time"}]
        queries += [{"table": table_name, "measure": None, "agg": "count", "group_by": [group], "time": time_day, "filters": {}, "sort": "time"} for group in group_columns]
        for measure in measure_columns:
            queries.append({"table": table_name, "measure": measure, "agg": "mean", "group_by": [], "time": time_day, "filters": {}, "sort": "time"})
            queries += [
                {"table": table_name, "measure": measure, "agg": "mean", "group_by": [group], "time": {"column": column_name, "grain": "week"}, "filters": {}, "sort": "time"}
                for group in group_columns if group != measure
            ]
        for query in queries:
            try:
                result = run_query(query, tables)
            except QueryError:
                continue
            for deviation in series_deviations(query, result.rows, span=span, top=2):
                found.append((deviation, describe_query(query)))
    found.sort(key=lambda item: abs(item[0].score), reverse=True)
    lines: list[str] = []
    seen_labels: set[tuple[str, str]] = set()
    for deviation, description in found:
        key = (deviation.label(), deviation.start)
        if key in seen_labels:
            continue
        seen_labels.add(key)
        lines.append(f"{describe_deviation(deviation)} (볼 집계: {description})")
        if len(lines) >= PRESCAN_CANDIDATES:
            break
    return lines


def build_result(
    run: AnalystRun,
    *,
    log: RunLog,
    dataset_name: str,
    findings_payload: dict[str, Any],
    findings_meta: dict[str, Any],
    checks: list[FindingCheck],
) -> dict[str, Any]:
    """Return the JSON-ready result of a run (also the input of report.py and score.py)."""
    findings = []
    for check in checks:
        findings.append({
            **check.finding,
            "check": {
                "verified": check.verified,
                "status": check.status,
                "reason": check.reason,
                "actual_ratio": check.actual_ratio,
                "window_value": check.window_value,
                "baseline_value": check.baseline_value,
                "metric_label": check.metric_label,
            },
        })
    return {
        "app": "analyst",
        "dataset": dataset_name,
        "model": log.model_name,
        "question": run.question,
        "help_level": run.help_level,
        "help_label": HELP_LEVELS.get(run.help_level, str(run.help_level)),
        "max_steps": run.max_steps,
        "stop_reason": run.stop_reason,
        "queries_run": len(run.executed),
        "loop_attempts": run.loop_attempts,
        "loop_steps": sum(1 for step in run.steps if step.status == "loop"),
        "steps": [asdict(step) for step in run.steps],
        "prescan": run.prescan,
        "notebook": run.notebook,
        "findings_ok": findings_meta.get("ok", False),
        "findings_attempts": findings_meta.get("attempts", 0),
        "findings_issues": findings_meta.get("issues", []),
        "findings": findings,
        "verified_count": sum(1 for check in checks if check.verified),
        "report_text": str(findings_payload.get("report") or ""),
        "summary": log.summary(),
    }


def _run_step(
    run: AnalystRun,
    number: int,
    *,
    llm: LocalLLM,
    log: RunLog,
    history: list[dict[str, str]],
    pending: str,
) -> tuple[StepRecord, str, str]:
    step = StepRecord(number=number)
    started = time.perf_counter()

    def validate(action: Any) -> list[str]:
        issues = action_issues(
            action, run.tables, spans=run.spans, executed_keys=run.executed_keys, queries_run=len(run.executed),
            unexplored_columns=_unexplored_columns(run),
        )
        if is_duplicate_issue(issues):
            run.loop_attempts += 1
            log.record("loop_detected", step_number=number, query=action.get("query"), issue=issues[0])
        return issues

    asked = ask_json(
        llm,
        messages=history + [{"role": "user", "content": pending}],
        schema=run.action_schema,
        log=log,
        step=f"step{number}",
        validate=validate,
        max_tokens=ACTION_MAX_TOKENS,
    )
    step.attempts = asked.attempts
    action = asked.data if isinstance(asked.data, dict) else {}
    step.action = str(action.get("action") or "")
    step.purpose = str(action.get("purpose") or "")
    if isinstance(action.get("query"), dict) and step.action == "query":
        step.query = normalize_query(action["query"])
        step.description = describe_query(step.query)
    assistant_text = json.dumps(action, ensure_ascii=False) if action else "(답 없음)"

    if not asked.ok:
        step.issues = asked.issues
        if asked.data is None:
            step.status = "llm_error"
        elif is_duplicate_issue(asked.issues):
            step.status = "loop"
        else:
            step.status = "invalid"
        step.seconds = round(time.perf_counter() - started, 2)
        log.record("step_failed", step_number=number, status=step.status, issues=asked.issues)
        reason = asked.issues[0] if asked.issues else "알 수 없는 오류"
        return step, assistant_text, f"Q{number}는 실행하지 못했습니다: {reason}"

    if step.action == "finish":
        step.status = "finish"
        step.seconds = round(time.perf_counter() - started, 2)
        log.record("finish", step_number=number, purpose=step.purpose)
        return step, json.dumps({"action": "finish", "purpose": step.purpose, "query": None}, ensure_ascii=False), ""

    query = step.query or {}
    full_result = run_query({**query, "limit": None}, run.tables)
    shown_rows = full_result.rows[: query["limit"]] if query.get("limit") else full_result.rows
    shown_result = QueryResult(columns=full_result.columns, rows=shown_rows, scanned_rows=full_result.scanned_rows)
    step.row_count = len(shown_rows)
    step.shown = format_result(shown_result, max_rows=SHOWN_ROWS)
    if run.help_level >= 1:
        step.hints = _hints_for(run, number, query, full_result)
    run.executed[number] = query
    run.executed_keys[query_key(query)] = number
    step.status = "ran"
    step.seconds = round(time.perf_counter() - started, 2)
    log.record("query_ran", step_number=number, description=step.description, rows=step.row_count, hints=step.hints)

    lines = [f"[Q{number} 결과] {step.description} — 행 {step.row_count}개", step.shown]
    if run.help_level >= 1:
        lines.append("[코드 힌트] " + ("평소와 크게 다른 구간:\n" + "\n".join(step.hints) if step.hints else "평소와 크게 다른 구간 없음"))
    return step, assistant_text, "\n".join(lines)


def _hints_for(run: AnalystRun, number: int, query: dict[str, Any], full_result: QueryResult) -> list[str]:
    metric = "건수" if query["agg"] == "count" else f"{query['measure']} {query['agg']}"
    if query.get("time"):
        span = run.spans.get((query["table"], query["time"]["column"]))
        deviations = series_deviations(query, full_result.rows, span=span, top=HINTS_PER_RESULT)
        for deviation in deviations:
            run.notebook.append({
                "query_number": number, "table": query["table"], "group": deviation.label(), "metric": metric,
                "start": deviation.start, "end": deviation.end, "ratio": deviation.ratio, "direction": deviation.direction,
            })
        return [describe_deviation(deviation) for deviation in deviations]
    if not query.get("group_by"):
        return []
    reference_rows = None
    window_days = total_days = 1
    span = _first_span(run.spans, query["table"])
    if (query.get("date_from") or query.get("date_to")) and span is not None:
        reference_rows = run_query({**query, "date_from": None, "date_to": None, "limit": None}, run.tables).rows
        first = parse_date(query["date_from"]) if query.get("date_from") else span.first
        last = parse_date(query["date_to"]) if query.get("date_to") else span.last
        window_days = max(1, (last - first).days + 1)
        total_days = span.days
    shifts = group_shifts(query, full_result.rows, reference_rows=reference_rows, window_days=window_days, total_days=total_days, top=HINTS_PER_RESULT)
    if reference_rows is not None:
        for shift in shifts:
            run.notebook.append({
                "query_number": number, "table": query["table"],
                "group": ", ".join(f"{column}={value}" for column, value in shift.group), "metric": metric,
                "start": query.get("date_from") or str(span.first), "end": query.get("date_to") or str(span.last),
                "ratio": round(shift.ratio, 2), "direction": "up" if shift.ratio >= 1 else "down",
            })
    return [describe_shift(shift) for shift in shifts]


def _ask_findings(
    run: AnalystRun, *, llm: LocalLLM, log: RunLog, history: list[dict[str, str]], pending: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    lines = [pending, "", f"조사를 마칩니다({run.stop_reason})."] if pending else [f"조사를 마칩니다({run.stop_reason})."]
    if run.help_level >= 1 and run.notebook:
        notes = sorted(run.notebook, key=lambda note: abs(note["ratio"] - 1), reverse=True)[:NOTEBOOK_LIMIT]
        lines.append("[코드가 메모한 단서]")
        lines += [
            f"- Q{note['query_number']} · {note['table']} · {note['group']} · {note['metric']} · "
            f"{note['start']}~{note['end']} · {note['ratio']}배 {'증가' if note['direction'] == 'up' else '감소'}"
            for note in notes
        ]
    executed_list = ", ".join(f"Q{number}" for number in run.executed) or "(없음)"
    lines.append(
        f"실행된 집계: {executed_list}. 위 결과에서 확인된 것만 findings로 정리하세요(최대 5개, 확실한 것부터).\n"
        "- table: 표 이름. column/value: 쪼갠 열과 그 값(표 전체면 둘 다 \"\")\n"
        "- metric: 건수면 \"count\", 숫자 열의 평균이면 그 열 이름\n"
        "- direction: \"up\" 또는 \"down\". ratio: 평소 대비 배율(2배면 2.0, 절반이면 0.5, 사라졌으면 0)\n"
        "- start_date/end_date: YYYY-MM-DD. evidence_query_index: 근거 집계 번호(Q3이면 3)\n"
        "- report: 비개발자가 읽을 한국어 3~4문장(언제, 무엇이, 얼마나)"
    )
    if not run.executed:
        log.record("findings_skipped", reason="실행된 집계가 없음")
        return {"findings": [], "report": ""}, {"ok": False, "attempts": 0, "issues": ["실행된 집계가 없어 발견을 쓸 수 없습니다."]}
    asked = ask_json(
        llm,
        messages=history + [{"role": "user", "content": "\n".join(lines)}],
        schema=FINDINGS_SCHEMA,
        log=log,
        step="findings",
        validate=lambda payload: findings_issues(payload, run.tables, executed=run.executed),
        max_tokens=FINDINGS_MAX_TOKENS,
    )
    payload = asked.data if isinstance(asked.data, dict) else {"findings": [], "report": ""}
    return payload, {"ok": asked.ok, "attempts": asked.attempts, "issues": asked.issues}


def _scan_columns(table: Table, *, exclude: str) -> tuple[list[str], list[str]]:
    group_columns: list[str] = []
    measure_columns: list[str] = []
    for column_name in table.columns:
        if column_name == exclude:
            continue
        values = [row[column_name] for row in table.rows if row[column_name] is not None]
        if not values:
            continue
        distinct = len(set(values))
        numeric = all(isinstance(value, (int, float)) for value in values[:2000])
        if 2 <= distinct <= PRESCAN_MAX_GROUPS:
            group_columns.append(column_name)
        has_float = any(isinstance(value, float) for value in values[:2000])
        if numeric and distinct < 0.9 * len(values) and (has_float or distinct > PRESCAN_MAX_GROUPS or distinct <= 15):
            measure_columns.append(column_name)
    return group_columns, measure_columns


def _fact_group_columns(tables: dict[str, Table], spans: dict[tuple[str, str], DateSpan]) -> list[str]:
    columns: list[str] = []
    for (table_name, column_name) in spans:
        group_columns, _ = _scan_columns(tables[table_name], exclude=column_name)
        columns += [column for column in group_columns if column not in columns]
    return columns


def _unexplored_columns(run: AnalystRun) -> list[str]:
    used = {column for query in run.executed.values() for column in [*query.get("group_by", []), *query.get("filters", {})]}
    return [column for column in run.group_columns if column not in used]


def _first_span(spans: dict[tuple[str, str], DateSpan], table_name: str) -> DateSpan | None:
    for (span_table, _), span in spans.items():
        if span_table == table_name:
            return span
    return None
