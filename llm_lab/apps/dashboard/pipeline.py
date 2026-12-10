"""
Dashboard - Pipeline

역할:
- 대시보드 빌더의 전체 흐름을 한 함수(build_dashboard)로 묶는다.
  1. 코드: 표 훑어보기(profile)
  2. LLM: 열 역할 → 코드 검사 → 고칠 곳 돌려주기(ask_json)
  3. LLM: KPI·차트 설계 → 코드 검사(validate_query + 역할 오용) → 고칠 곳 돌려주기
  4. 코드: 집계 실행, 일 단위 계열로 튀는 날 판정
  5. LLM: 코드가 계산한 사실 표만 보고 해설 3줄 → 지어낸 숫자 검사
  6. 코드: HTML 한 장, spec.json, result.json 저장
- 어느 단계든 LLM이 횟수 상한 안에 통과하지 못하면 코드 기본값으로 채우고 "LLM 실패 → 기본값"을 기록한다.

중요 정책:
- 이 모듈은 answer/ 폴더를 읽지 않는다. 입력은 load_input_folder가 준 표뿐이다(D-003).
- 메시지는 [고정 system, profile + 단계별 지시] 순서다. 앞부분이 같아 서버가 입력을 재사용한다(00_speed.md).
- llm 인자는 LocalLLM과 같은 chat()만 있으면 된다. 시험에서는 가짜 LLM을 넣는다.
- 역할이 정해진 뒤 date 역할 열은 한 번만 날짜 객체로 바꿔 둔다. core의 parse_date가 행마다 여러 형식을
  차례로 시도해 hard_orders(8자리 숫자 날짜, 7.6만 행)에서 집계 한 번에 5초 넘게 걸렸기 때문이다(시각 정보는 버린다).
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any

from llm_lab.core.agent import RunLog, ask_json, write_json
from llm_lab.core.aggregate import run_query
from llm_lab.core.table import Table, parse_date, profile_dataset
from llm_lab.errors import LabError
from llm_lab.apps.dashboard.anomalies import build_daily_series, scan_series
from llm_lab.apps.dashboard.design import (
    Design,
    DesignItem,
    design_issues,
    design_schema,
    design_task_text,
    items_from_answer,
    salvage_design,
)
from llm_lab.apps.dashboard.render import ChartView, PageView, render_page
from llm_lab.apps.dashboard.roles import ROLE_RULES, fact_table, role_schema, role_task_text, salvage_roles, validate_roles
from llm_lab.apps.dashboard.summary import (
    SUMMARY_SCHEMA,
    build_facts,
    default_summary,
    format_number,
    summary_issues,
    summary_task_text,
)

SYSTEM_PROMPT = (
    "당신은 데이터 대시보드를 설계하는 분석가입니다. 계산은 코드가 하고, 당신은 판단만 JSON으로 짧게 답합니다.\n" + ROLE_RULES
)
DRAWN_SERIES = 5
SCANNED_SERIES = 12
FLAGS_PER_CHART = 8
AGG_LABELS = {"count": "건수", "sum": "합계", "mean": "평균", "count_distinct": "종류 수", "min": "최소", "max": "최대"}


@dataclass
class StepReport:
    """How one LLM step went."""

    ok: bool
    attempts: int
    llm_seconds: float
    fallback: bool = False
    issues: list[str] = field(default_factory=list)


@dataclass
class DashboardOutcome:
    """Paths and the machine-readable result of one dashboard run."""

    html_path: Any
    result: dict[str, Any]


def build_dashboard(
    tables: dict[str, Table],
    llm: Any,
    log: RunLog,
    *,
    dataset_name: str,
    model_name: str,
    max_attempts: int = 3,
) -> DashboardOutcome:
    """Run the whole dashboard pipeline and write dashboard.html, spec.json and result.json into log.dir."""
    profile_started = time.perf_counter()
    profile_text = profile_dataset(tables)
    log.record("profile", chars=len(profile_text), seconds=round(time.perf_counter() - profile_started, 2))
    steps: dict[str, StepReport] = {}
    fallbacks: list[str] = []

    roles_with_source, steps["roles"] = _infer_roles(tables, llm, log, profile_text, max_attempts)
    roles = {key: role for key, (role, _) in roles_with_source.items()}
    tables = with_parsed_dates(tables, roles)
    if steps["roles"].fallback:
        fallbacks.append("열 역할(일부 또는 전체)")

    design, steps["design"] = _design_dashboard(tables, roles, llm, log, profile_text, max_attempts)
    if steps["design"].fallback:
        fallbacks.append("KPI·차트 설계(모자란 항목)")
    return finish_dashboard(
        tables,
        llm,
        log,
        dataset_name=dataset_name,
        model_name=model_name,
        roles_with_source=roles_with_source,
        design=design,
        steps=steps,
        fallbacks=fallbacks,
        profile_text=profile_text,
        max_attempts=max_attempts,
    )


def finish_dashboard(
    tables: dict[str, Table],
    llm: Any,
    log: RunLog,
    *,
    dataset_name: str,
    model_name: str,
    roles_with_source: dict[str, tuple[str, str]],
    design: Design,
    steps: dict[str, StepReport],
    fallbacks: list[str],
    profile_text: str,
    max_attempts: int = 3,
) -> DashboardOutcome:
    """Compute, summarize, render and save (shared by a fresh run and the conversational edit)."""
    compute_started = time.perf_counter()
    kpi_rows = [_compute_kpi(item, tables) for item in design.kpis]
    chart_views: list[ChartView] = []
    anomalies: list[dict[str, Any]] = []
    for chart_index, item in enumerate(design.charts):
        view, chart_anomalies = _compute_chart(chart_index, item, tables)
        chart_views.append(view)
        anomalies.extend(chart_anomalies)
    log.record(
        "compute",
        seconds=round(time.perf_counter() - compute_started, 2),
        charts=len(chart_views),
        anomalies=len(anomalies),
    )

    dataset_line = _dataset_line(tables, roles_with_source)
    kpi_values = [(item.title, value_text) for item, (value_text, _, _) in zip(design.kpis, kpi_rows) if value_text != "-"]
    bar_leaders = _bar_leaders(design, chart_views)
    facts_text = build_facts(dataset_line=dataset_line, kpi_values=kpi_values, anomalies=anomalies, bar_leaders=bar_leaders)
    log.record("facts", text=facts_text)
    summary_lines, steps["summary"] = _write_summary(llm, log, profile_text, facts_text, max_attempts)
    if steps["summary"].fallback:
        summary_lines = default_summary(dataset_line=dataset_line, kpi_values=kpi_values, anomalies=anomalies, bar_leaders=bar_leaders)
        fallbacks.append("해설 3줄")

    page = PageView(
        title=f"자동 대시보드: {dataset_name}",
        subtitle=f"모델 {model_name} · {dataset_line} · {time.strftime('%Y-%m-%d %H:%M')}",
        kpis=[
            (item.title, display, note, item.source) for item, (_, display, note) in zip(design.kpis, kpi_rows)
        ],
        charts=chart_views,
        summary_lines=summary_lines,
        summary_source="default" if steps["summary"].fallback else "llm",
        anomalies=anomalies,
        roles=[(*key.split(".", 1), role, source) for key, (role, source) in roles_with_source.items()],
        fallbacks=fallbacks,
    )
    html_path = log.dir / "dashboard.html"
    html_path.write_text(render_page(page), encoding="utf-8")

    spec = {
        "dataset": dataset_name,
        "roles": {key: {"role": role, "source": source} for key, (role, source) in roles_with_source.items()},
        **design.to_payload(),
        "summary": summary_lines,
    }
    write_json(log.dir / "spec.json", spec)
    for step_name, report in steps.items():
        log.record(f"{step_name}.done", ok=report.ok, attempts=report.attempts, fallback=report.fallback)
    result = {
        "dataset": dataset_name,
        "model": model_name,
        "run_dir": str(log.dir),
        "steps": {name: vars(report) for name, report in steps.items()},
        "roles": spec["roles"],
        "kpi_count": len(design.kpis),
        "chart_count": len(design.charts),
        "valid_chart_count": sum(1 for view in chart_views if not view.note.startswith("집계 실패")),
        "llm_kpi_count": sum(1 for item in design.kpis if item.source == "llm"),
        "llm_chart_count": sum(1 for item in design.charts if item.source == "llm"),
        "fallbacks": fallbacks,
        "anomalies": anomalies,
        "summary": summary_lines,
        "summary_source": page.summary_source,
        "timings": log.summary(),
    }
    write_json(log.dir / "result.json", result)
    log.record("run_end", **result["timings"])
    return DashboardOutcome(html_path=html_path, result=result)


def with_parsed_dates(tables: dict[str, Table], roles: dict[str, str]) -> dict[str, Table]:
    """Return copies of tables whose date-role columns hold date objects (parsed once, fast to aggregate)."""
    converted: dict[str, Table] = {}
    for name, table in tables.items():
        date_columns = [column for column in table.columns if roles.get(f"{name}.{column}") == "date"]
        if not date_columns:
            converted[name] = table
            continue
        rows = []
        for row in table.rows:
            new_row = dict(row)
            for column in date_columns:
                parsed = parse_date(row[column])
                if parsed is not None:
                    new_row[column] = parsed
            rows.append(new_row)
        converted[name] = Table(name=table.name, columns=list(table.columns), rows=rows)
    return converted


def base_messages(profile_text: str, task_text: str) -> list[dict[str, str]]:
    """Return [fixed system, profile + task] so the shared prefix can be reused by the server cache."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{profile_text}\n\n{task_text}"},
    ]


def _infer_roles(
    tables: dict[str, Table], llm: Any, log: RunLog, profile_text: str, max_attempts: int
) -> tuple[dict[str, tuple[str, str]], StepReport]:
    outcome = ask_json(
        llm,
        messages=base_messages(profile_text, role_task_text()),
        schema=role_schema(tables),
        log=log,
        step="roles",
        validate=lambda data: validate_roles(data, tables),
        max_attempts=max_attempts,
        max_tokens=500,
    )
    roles_with_source = salvage_roles(outcome.data, tables)
    if not outcome.ok:
        log.record("roles.fallback", note="LLM 실패 → 기본값", columns=[key for key, (_, source) in roles_with_source.items() if source != "llm"])
    report = StepReport(
        ok=outcome.ok, attempts=outcome.attempts, llm_seconds=outcome.llm_seconds, fallback=not outcome.ok, issues=outcome.issues
    )
    return roles_with_source, report


def _design_dashboard(
    tables: dict[str, Table], roles: dict[str, str], llm: Any, log: RunLog, profile_text: str, max_attempts: int
) -> tuple[Design, StepReport]:
    outcome = ask_json(
        llm,
        messages=base_messages(profile_text, design_task_text(tables, roles)),
        schema=design_schema(tables),
        log=log,
        step="design",
        validate=lambda data: design_issues(data, tables, roles),
        max_attempts=max_attempts,
        max_tokens=1600,
    )
    if outcome.ok:
        items = items_from_answer(outcome.data)
        design = Design(kpis=[item for item in items if item.kind == "kpi"], charts=[item for item in items if item.kind == "chart"])
        added = 0
    else:
        design, added = salvage_design(outcome.data, tables, roles)
        log.record("design.fallback", note="LLM 실패 → 기본값", defaults_added=added)
    report = StepReport(
        ok=outcome.ok, attempts=outcome.attempts, llm_seconds=outcome.llm_seconds, fallback=added > 0, issues=outcome.issues
    )
    return design, report


def _write_summary(llm: Any, log: RunLog, profile_text: str, facts_text: str, max_attempts: int) -> tuple[list[str], StepReport]:
    outcome = ask_json(
        llm,
        messages=base_messages(profile_text, summary_task_text(facts_text)),
        schema=SUMMARY_SCHEMA,
        log=log,
        step="summary",
        validate=lambda data: summary_issues(data, facts_text),
        max_attempts=max_attempts,
        max_tokens=450,
        temperature=0.3,
    )
    lines = [str(line) for line in (outcome.data or {}).get("lines", [])] if outcome.ok else []
    if not outcome.ok:
        log.record("summary.fallback", note="LLM 실패 → 기본값")
    report = StepReport(
        ok=outcome.ok, attempts=outcome.attempts, llm_seconds=outcome.llm_seconds, fallback=not outcome.ok, issues=outcome.issues
    )
    return lines, report


def _compute_kpi(item: DesignItem, tables: dict[str, Table]) -> tuple[str, str, str]:
    """Return (plain value for facts, display value, note) of one KPI card."""
    note = _query_caption(item.query, include_table=False)
    try:
        result = run_query(item.query, tables)
    except LabError as error:
        return "-", "-", f"집계 실패: {error.user_message[:60]}"
    if not result.rows:
        return "-", "-", note + " · 데이터 없음"
    value = result.rows[0]["value"]
    display = f"{value:,.2f}".rstrip("0").rstrip(".") if isinstance(value, float) else f"{value:,}"
    return format_number(value), display, note


def _compute_chart(chart_index: int, item: DesignItem, tables: dict[str, Table]) -> tuple[ChartView, list[dict[str, Any]]]:
    query = item.query
    view = ChartView(title=item.title, chart_type=item.chart_type, caption=_query_caption(query), source=item.source)
    try:
        result = run_query(query, tables)
    except LabError as error:
        view.note = f"집계 실패: {error.user_message[:80]}"
        return view, []
    group_column = (query.get("group_by") or [None])[0]
    if item.chart_type != "line":
        view.bar_items = [(_label(row.get(group_column)), float(row["value"])) for row in result.rows]
        return view, []

    grain = query["time"]["grain"]
    if grain == "day":
        drawn = build_daily_series(result.rows, group_column=group_column, agg=query["agg"], max_series=DRAWN_SERIES)
        if drawn:
            view.labels = [day.isoformat()[5:] for day in drawn[0].days]
            view.series = {series.name: series.values for series in drawn}
    else:
        periods = sorted({str(row["period"]) for row in result.rows})
        values_by_name: dict[str, dict[str, float]] = {}
        for row in result.rows:
            name = _label(row.get(group_column)) if group_column else "전체"
            values_by_name.setdefault(name, {})[str(row["period"])] = float(row["value"])
        names = sorted(values_by_name, key=lambda name: sum(values_by_name[name].values()), reverse=True)[:DRAWN_SERIES]
        view.labels = periods
        view.series = {name: [values_by_name[name].get(period) for period in periods] for name in names}
    if group_column and len({row.get(group_column) for row in result.rows}) > DRAWN_SERIES:
        view.note = f"상위 {DRAWN_SERIES}개 계열만 그림"

    if grain == "day":
        daily_rows = result.rows
    else:
        daily_query = copy.deepcopy(query)
        daily_query["time"]["grain"] = "day"
        daily_rows = run_query(daily_query, tables).rows
    scanned = scan_series(
        build_daily_series(daily_rows, group_column=group_column, agg=query["agg"], max_series=SCANNED_SERIES),
        max_flags=FLAGS_PER_CHART,
    )
    anomalies: list[dict[str, Any]] = []
    strongest_week = None
    for series_flags in scanned:
        series = series_flags.series
        drawn_here = series.name in view.series
        for flag in series_flags.flags:
            anomalies.append(
                {
                    "chart_index": chart_index,
                    "chart_title": item.title,
                    "chart_source": item.source,
                    "table": query["table"],
                    "measure": query.get("measure"),
                    "agg": query["agg"],
                    "filters": dict(query.get("filters") or {}),
                    "group": dict(series.group),
                    "series": series.name,
                    "kind": flag.kind,
                    "date": flag.day.isoformat(),
                    "start": flag.first_day.isoformat(),
                    "end": flag.last_day.isoformat(),
                    "value": flag.value,
                    "baseline": flag.baseline,
                    "change_percent": flag.change_percent,
                    "z": flag.z_score,
                    "direction": flag.direction,
                    "drawn": drawn_here,
                }
            )
            if grain != "day" or not drawn_here:
                continue
            first_day = series.days[0]
            if flag.kind == "day":
                index = (flag.day - first_day).days
                value = view.series[series.name][index]
                if value is not None:
                    view.markers.append((index, value, flag.direction))
            elif strongest_week is None or abs(flag.z_score) > abs(strongest_week[0].z_score):
                strongest_week = (flag, first_day, series.name)
    if strongest_week:
        flag, first_day, name = strongest_week
        start_index = max(0, (flag.first_day - first_day).days)
        end_index = min(len(view.labels) - 1, (flag.last_day - first_day).days)
        view.highlight = (start_index, end_index)
        view.highlight_label = f"{name} 7일 평균 {flag.change_percent:+.0f}%"
    return view, anomalies


def _bar_leaders(design: Design, views: list[ChartView]) -> list[str]:
    leaders = []
    for item, view in zip(design.charts, views):
        if item.chart_type == "bar" and view.bar_items:
            label, value = view.bar_items[0]
            leaders.append(f"{item.title} 1위: {label} {format_number(value)}")
    return leaders[:3]


def _dataset_line(tables: dict[str, Table], roles_with_source: dict[str, tuple[str, str]]) -> str:
    table = fact_table(tables)
    date_column = next((name for name in table.columns if roles_with_source.get(f"{table.name}.{name}", ("",))[0] == "date"), None)
    text = f"표 {table.name} {len(table.rows)}행"
    if date_column:
        days = [day for day in (parse_date(row[date_column]) for row in table.rows) if day is not None]
        if days:
            text += f", 기간 {min(days).isoformat()}~{max(days).isoformat()}"
    return text


def _query_caption(query: dict[str, Any], *, include_table: bool = True) -> str:
    agg = query.get("agg")
    measure = query.get("measure")
    parts = [f"표 {query.get('table')}"] if include_table else []
    parts.append(f"{AGG_LABELS.get(agg, agg)}({measure})" if measure else AGG_LABELS.get(agg, str(agg)))
    if query.get("group_by"):
        parts.append("묶음 " + ", ".join(query["group_by"]))
    if query.get("time"):
        parts.append(f"{query['time']['column']} {query['time']['grain']} 단위")
    if query.get("filters"):
        parts.append("필터 " + ", ".join(f"{name}={value}" for name, value in query["filters"].items()))
    return " · ".join(parts)


def _label(value: Any) -> str:
    return "(빈 값)" if value is None else str(value)
