"""
Dashboard - Conversational Edit (D-001 대화형 확장)

역할:
- 이전 실행의 spec.json과 사용자의 한국어 요청을 받아, LLM이 "무엇을 빼고 무엇을 더할지"만 JSON으로 답한다.
  설계 전체를 다시 쓰게 하지 않는다(답이 짧아야 빠르다).
- 새로 더한 항목은 처음 설계와 같은 검사(validate_query + 역할 오용 + 필터 값)를 거친다.
- 끝내 통과하지 못하면 이전 설계를 그대로 두고 "LLM 실패 → 기본값(수정 안 함)"으로 기록한다.
- 그 뒤 집계·튀는 날·해설·HTML은 처음 실행과 같은 코드(finish_dashboard)로 다시 만든다.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llm_lab.core.agent import RunLog, ask_json
from llm_lab.core.table import Table, profile_dataset
from llm_lab.errors import LabError
from llm_lab.apps.dashboard.design import (
    DESIGN_RULES,
    Design,
    design_from_payload,
    design_schema,
    item_issues,
    items_from_answer,
)
from llm_lab.apps.dashboard.pipeline import (
    AGG_LABELS,
    DashboardOutcome,
    StepReport,
    base_messages,
    finish_dashboard,
    with_parsed_dates,
)

EDIT_KPI_RANGE = (1, 4)
EDIT_CHART_RANGE = (1, 6)


def edit_schema(tables: dict[str, Table]) -> dict[str, Any]:
    """Return the JSON schema of an edit answer: indexes to remove and items to add."""
    full = design_schema(tables)
    kpi_item = full["properties"]["kpis"]["items"]
    chart_item = full["properties"]["charts"]["items"]
    index_list = {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 9}, "maxItems": 6}
    return {
        "type": "object",
        "properties": {
            "remove_kpis": index_list,
            "remove_charts": index_list,
            "add_kpis": {"type": "array", "items": kpi_item, "maxItems": 2},
            "add_charts": {"type": "array", "items": chart_item, "maxItems": 3},
        },
        "required": ["remove_kpis", "remove_charts", "add_kpis", "add_charts"],
        "additionalProperties": False,
    }


def apply_edit(design: Design, data: dict[str, Any]) -> Design:
    """Return a new design with the requested removals and additions (no validation)."""
    remove_kpis = set(data.get("remove_kpis") or [])
    remove_charts = set(data.get("remove_charts") or [])
    added = items_from_answer({"kpis": data.get("add_kpis") or [], "charts": data.get("add_charts") or []})
    return Design(
        kpis=[item for number, item in enumerate(design.kpis, start=1) if number not in remove_kpis]
        + [item for item in added if item.kind == "kpi"],
        charts=[item for number, item in enumerate(design.charts, start=1) if number not in remove_charts]
        + [item for item in added if item.kind == "chart"],
    )


def edit_issues(data: Any, design: Design, tables: dict[str, Table], roles: dict[str, str]) -> list[str]:
    """Return Korean issues of an edit answer."""
    if not isinstance(data, dict):
        return ["JSON 객체로 답하세요."]
    issues = []
    for key, limit in (("remove_kpis", len(design.kpis)), ("remove_charts", len(design.charts))):
        bad = [number for number in data.get(key) or [] if not 1 <= number <= limit]
        if bad:
            issues.append(f"{key}의 번호 {bad}는 없습니다(1~{limit}).")
    added = items_from_answer({"kpis": data.get("add_kpis") or [], "charts": data.get("add_charts") or []})
    for number, item in enumerate(added, start=1):
        issues.extend(f"추가 {number} '{item.title}': {issue}" for issue in item_issues(item, tables, roles))
    if not any(data.get(key) for key in ("remove_kpis", "remove_charts", "add_kpis", "add_charts")):
        issues.append("아무것도 바꾸지 않았습니다. 요청대로 빼거나 더하세요.")
    edited = apply_edit(design, data)
    if not EDIT_KPI_RANGE[0] <= len(edited.kpis) <= EDIT_KPI_RANGE[1]:
        issues.append(f"수정 뒤 KPI가 {len(edited.kpis)}개입니다. {EDIT_KPI_RANGE[0]}~{EDIT_KPI_RANGE[1]}개여야 합니다.")
    if not EDIT_CHART_RANGE[0] <= len(edited.charts) <= EDIT_CHART_RANGE[1]:
        issues.append(f"수정 뒤 차트가 {len(edited.charts)}개입니다. {EDIT_CHART_RANGE[0]}~{EDIT_CHART_RANGE[1]}개여야 합니다.")
    return issues


def current_design_text(design: Design) -> str:
    """Return a numbered compact listing of the current KPIs and charts for the edit prompt."""
    lines = ["지금 대시보드:"]
    for number, item in enumerate(design.kpis, start=1):
        lines.append(f"- KPI {number}: {item.title} | {_short_query(item.query)}")
    for number, item in enumerate(design.charts, start=1):
        lines.append(f"- 차트 {number} ({item.chart_type}): {item.title} | {_short_query(item.query)}")
    return "\n".join(lines)


def edit_dashboard(
    tables: dict[str, Table],
    llm: Any,
    log: RunLog,
    *,
    from_dir: Path,
    request: str,
    dataset_name: str,
    model_name: str,
    max_attempts: int = 3,
) -> DashboardOutcome:
    """Apply one Korean edit request to a previous run's spec and re-render into log.dir."""
    try:
        spec = json.loads((Path(from_dir) / "spec.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LabError("이전 실행의 spec.json을 읽을 수 없습니다.", detail=str(error)) from error
    roles_with_source = {key: (value["role"], value["source"]) for key, value in spec["roles"].items()}
    roles = {key: role for key, (role, _) in roles_with_source.items()}
    design = design_from_payload(spec)
    profile_text = profile_dataset(tables)
    tables = with_parsed_dates(tables, roles)
    task_text = "\n".join(
        [
            current_design_text(design),
            "",
            DESIGN_RULES,
            "",
            f"사용자 요청: {request}",
            "요청을 반영하려면 뺄 번호(remove_kpis, remove_charts)와 더할 항목(add_kpis, add_charts)만 JSON으로 답하세요.",
        ]
    )
    log.record("edit_request", request=request, from_dir=str(from_dir))
    outcome = ask_json(
        llm,
        messages=base_messages(profile_text, task_text),
        schema=edit_schema(tables),
        log=log,
        step="edit",
        validate=lambda data: edit_issues(data, design, tables, roles),
        max_attempts=max_attempts,
        max_tokens=900,
    )
    fallbacks = []
    if outcome.ok:
        design = apply_edit(design, outcome.data)
    else:
        fallbacks.append("대화형 수정(이전 설계 유지)")
        log.record("edit.fallback", note="LLM 실패 → 기본값(수정 안 함)")
    report = StepReport(
        ok=outcome.ok, attempts=outcome.attempts, llm_seconds=outcome.llm_seconds, fallback=not outcome.ok, issues=outcome.issues
    )
    return finish_dashboard(
        tables,
        llm,
        log,
        dataset_name=dataset_name,
        model_name=model_name,
        roles_with_source=roles_with_source,
        design=design,
        steps={"edit": report},
        fallbacks=fallbacks,
        profile_text=profile_text,
        max_attempts=max_attempts,
    )


def _short_query(query: dict[str, Any]) -> str:
    agg = AGG_LABELS.get(query.get("agg"), query.get("agg"))
    text = f"{query.get('table')} {agg}({query.get('measure') or ''})"
    if query.get("group_by"):
        text += f" 묶음 {','.join(query['group_by'])}"
    if query.get("time"):
        text += f" 시간 {query['time']['column']}/{query['time']['grain']}"
    if query.get("filters"):
        text += " 필터 " + ",".join(f"{name}={value}" for name, value in query["filters"].items())
    return text
