"""
Local LLM Lab - LLM Blueprint Writer

역할:
- 한 줄 한국어 주제(예: "물류센터 일별 출고 데이터")에서 로컬 LLM이 새 데이터 설계도 초안을 쓰게 한다(D-002, D-007).
- 2B·4B 모델도 해낼 수 있게 작은 단계 셋으로 나눈다.
  1단계 뼈대(이름, 표, 열 목록과 종류) → 2단계 열마다 세부 → 3단계 숨긴 사건 2~3개.
- 설계도 조립, 검사(normalize_blueprint), 숨긴 사건이 데이터에 실제로 보이는지 확인은 코드가 한다(D-004).

중요 정책:
- 단계마다 짧은 JSON 스키마로 답 형식을 묶고, 코드가 찾은 문제를 번호 목록으로 돌려줘 고치게 한다(ask_json, 횟수 상한).
- 시드, 시작일, 기간, 요일 배율, 예측 구간, id 열, 날짜 형식은 코드가 채운다. LLM이 덜 쓸수록 빠르고 덜 틀린다.
- 횟수 상한을 넘겨도 실패를 숨기지 않는다. 마지막 초안과 남은 문제를 그대로 돌려주고, 파일 이름에 failed를 붙인다.
  최종 설계도가 검사를 통과해도, 어느 단계든 상한에 걸렸으면 그 단계의 마지막 문제를 남은 문제로 보고하고 실패로 친다.

주의:
- 초안은 fact 표 1개짜리다. 여러 표 연결(ref)은 작은 모델에게 맡기지 않는다.
- 3단계 검사는 행을 실제로 만들어 사건 효과를 잰다(수 초). 답에 쓰이는 정답지를 LLM에게 보여 주지는 않는다.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from llm_lab.core.agent import RunLog, ask_json, write_json
from llm_lab.core.llm import LocalLLM
from llm_lab.datagen.blueprint import normalize_blueprint
from llm_lab.datagen.checks import measure_events
from llm_lab.datagen.generator import generate_dataset
from llm_lab.errors import BlueprintError, GenerationError

DRAFT_START_DATE = date(2026, 1, 5)
DRAFT_DAYS = 120
DRAFT_HOLDOUT_DAYS = 14
EVENT_EARLIEST_DAY = 7
EVENT_END_LIMIT_DAY = DRAFT_DAYS - DRAFT_HOLDOUT_DAYS
DRAFT_DATE_FORMAT = "%Y-%m-%d %H:%M"
SLUG_REGEX = "^[a-z][a-z0-9_]{2,30}$"
SCENARIO_COLUMN_LISTS = ("category_columns", "number_columns", "text_columns")
EVENT_KINDS_FOR_LLM = ("volume", "metric", "drop")
WEEKLY_PATTERNS: dict[str, list[float]] = {
    "평일에 많음": [1.1, 1.05, 1.0, 1.0, 1.05, 0.6, 0.5],
    "주말에 많음": [0.85, 0.85, 0.9, 0.9, 1.0, 1.4, 1.3],
    "비슷함": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
}
ALL_ROWS_FILTER = "전체"
STEP_SCENARIO = "1_scenario"
STEP_EVENTS = "3_events"

SYSTEM_PROMPT = (
    "당신은 합성(가상) 업무 데이터의 설계를 돕습니다. 주제에 맞는 표 하나를 단계별로 설계합니다.\n"
    "- 실제 회사·개인 정보는 쓰지 않습니다.\n"
    "- 요청한 JSON만 짧게 답합니다.\n"
    "- 열 이름과 값은 한국어로 씁니다. 영어는 name, table_name 같은 식별자에만 씁니다."
)


@dataclass
class DraftResult:
    """Outcome of one LLM blueprint draft: the last draft, attempts and anything still wrong."""

    topic: str
    blueprint: dict[str, Any]
    success: bool
    step_attempts: dict[str, int] = field(default_factory=dict)
    failed_steps: list[str] = field(default_factory=list)
    remaining_issues: list[str] = field(default_factory=list)
    event_checks: list[dict[str, Any]] = field(default_factory=list)
    code_fixes: list[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        """Return the dataset name the LLM chose, or a fallback."""
        name = self.blueprint.get("name") if isinstance(self.blueprint, dict) else None
        return name if isinstance(name, str) and name else "draft"

    @property
    def total_attempts(self) -> int:
        """Return the number of LLM answers asked for across all steps."""
        return sum(self.step_attempts.values())


def write_blueprint_draft(
    llm: LocalLLM,
    topic: str,
    *,
    log: RunLog,
    max_attempts: int = 3,
    description: str = "",
) -> DraftResult:
    """Let the local LLM write a blueprint in three small validated steps and assemble it with code."""
    topic = topic.strip()
    step_attempts: dict[str, int] = {}
    failed_steps: list[str] = []
    code_fixes: list[str] = []

    def repair_then_check_scenario(scenario: Any) -> list[str]:
        fixes = repair_scenario(scenario)
        if fixes:
            code_fixes.extend(fix for fix in fixes if fix not in code_fixes)
            log.record(f"{STEP_SCENARIO}.code_fixes", fixes=fixes)
        return scenario_issues(scenario)

    scenario_step = ask_json(
        llm,
        messages=_messages(topic, _scenario_request()),
        schema=scenario_schema(),
        log=log,
        step=STEP_SCENARIO,
        validate=repair_then_check_scenario,
        max_attempts=max_attempts,
        max_tokens=350,
    )
    step_attempts[STEP_SCENARIO] = scenario_step.attempts
    if not scenario_step.ok or not isinstance(scenario_step.data, dict):
        failed_steps.append(STEP_SCENARIO)
        last_reply = scenario_step.data if isinstance(scenario_step.data, dict) else {}
        log.record("draft.stopped", reason="1단계 실패로 뒤 단계를 진행하지 않음", issues=scenario_step.issues)
        return DraftResult(
            topic=topic,
            blueprint=last_reply,
            success=False,
            step_attempts=step_attempts,
            failed_steps=failed_steps,
            remaining_issues=[f"[1단계] {issue}" for issue in scenario_step.issues],
            code_fixes=code_fixes,
        )
    scenario = scenario_step.data

    def repair_then_check_column(column_name: str, column_kind: str, detail: Any) -> list[str]:
        fixes = repair_column_detail(column_name, column_kind, detail)
        if fixes:
            code_fixes.extend(fix for fix in fixes if fix not in code_fixes)
            log.record(f"2_column:{column_name}.code_fixes", fixes=fixes)
        return column_detail_issues(column_name, column_kind, detail)

    unresolved_issues: list[str] = []
    details: dict[str, dict[str, Any] | None] = {}
    for column in scenario_columns(scenario):
        column_name = column["name"]
        column_kind = column["kind"]
        step_name = f"2_column:{column_name}"
        column_step = ask_json(
            llm,
            messages=_messages(topic, _column_request(scenario, column_name, column_kind)),
            schema=column_detail_schema(column_kind),
            log=log,
            step=step_name,
            validate=lambda detail, name=column_name, kind=column_kind: repair_then_check_column(name, kind, detail),
            max_attempts=max_attempts,
            max_tokens=250,
        )
        step_attempts[step_name] = column_step.attempts
        details[column_name] = column_step.data if isinstance(column_step.data, dict) else None
        if not column_step.ok:
            failed_steps.append(step_name)
            unresolved_issues += [f"[{step_name}] {issue}" for issue in column_step.issues]

    columns_ok = not failed_steps
    events_step = ask_json(
        llm,
        messages=_messages(topic, _events_request(scenario, details)),
        schema=events_schema(scenario, details),
        log=log,
        step=STEP_EVENTS,
        validate=lambda data: event_issues(
            _events_of(data), scenario, details, topic=topic, check_dataset=columns_ok
        ),
        max_attempts=max_attempts,
        max_tokens=450,
    )
    step_attempts[STEP_EVENTS] = events_step.attempts
    if not events_step.ok:
        failed_steps.append(STEP_EVENTS)
        unresolved_issues += [f"[{STEP_EVENTS}] {issue}" for issue in events_step.issues]

    blueprint = assemble_blueprint(topic, scenario, details, _events_of(events_step.data), description=description)
    final_issues, event_checks = final_check(blueprint)
    remaining_issues = unresolved_issues or final_issues
    log.record("draft.final", success=not remaining_issues, issues=remaining_issues, final_check_issues=final_issues)
    return DraftResult(
        topic=topic,
        blueprint=blueprint,
        success=not remaining_issues,
        step_attempts=step_attempts,
        failed_steps=failed_steps,
        remaining_issues=remaining_issues,
        event_checks=event_checks,
        code_fixes=code_fixes,
    )


def save_draft(result: DraftResult, drafts_dir: Path) -> Path:
    """Write the draft as <name>.json (or <name>.failed.json) without overwriting earlier drafts."""
    drafts_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".json" if result.success else ".failed.json"
    target = drafts_dir / f"{result.name}{suffix}"
    copy_number = 2
    while target.exists():
        target = drafts_dir / f"{result.name}_{copy_number}{suffix}"
        copy_number += 1
    write_json(target, result.blueprint)
    return target


# ---------------------------------------------------------------- schemas


def scenario_schema() -> dict[str, Any]:
    """Return the step-1 JSON schema: names, table skeleton and column names grouped by kind.

    Separate lists (instead of one list with a kind field) let the grammar itself guarantee
    at least one category and one number column, which a 2B model otherwise kept missing.
    """
    column_name = {"type": "string", "minLength": 1, "maxLength": 20}
    return {
        "type": "object",
        "properties": {
            "name": {"type": "string", "pattern": SLUG_REGEX},
            "title": {"type": "string", "minLength": 2, "maxLength": 30},
            "table_name": {"type": "string", "pattern": SLUG_REGEX},
            "id_column": {"type": "string", "minLength": 1, "maxLength": 20},
            "date_column": {"type": "string", "minLength": 1, "maxLength": 20},
            "daily_rows": {"type": "integer", "minimum": 20, "maximum": 1000},
            "weekly_pattern": {"type": "string", "enum": list(WEEKLY_PATTERNS)},
            "category_columns": {"type": "array", "minItems": 1, "maxItems": 3, "items": column_name},
            "number_columns": {"type": "array", "minItems": 1, "maxItems": 3, "items": column_name},
            "text_columns": {"type": "array", "minItems": 0, "maxItems": 1, "items": column_name},
        },
        "required": [
            "name", "title", "table_name", "id_column", "date_column", "daily_rows", "weekly_pattern",
            *SCENARIO_COLUMN_LISTS,
        ],
        "additionalProperties": False,
    }


def column_detail_schema(column_kind: str) -> dict[str, Any]:
    """Return the step-2 JSON schema for one column of the given kind."""
    if column_kind == "category":
        value_item = {
            "type": "object",
            "properties": {
                "value": {"type": "string", "minLength": 1, "maxLength": 15},
                "weight": {"type": "integer", "minimum": 1, "maximum": 100},
            },
            "required": ["value", "weight"],
            "additionalProperties": False,
        }
        properties: dict[str, Any] = {"values": {"type": "array", "minItems": 2, "maxItems": 6, "items": value_item}}
    elif column_kind == "number":
        properties = {
            "mean": {"type": "number"},
            "sd": {"type": "number"},
            "min": {"type": "number"},
            "max": {"type": "number"},
            "decimals": {"type": "integer", "minimum": 0, "maximum": 2},
        }
    else:
        properties = {
            "samples": {
                "type": "array",
                "minItems": 3,
                "maxItems": 5,
                "items": {"type": "string", "minLength": 2, "maxLength": 30},
            }
        }
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def events_schema(scenario: dict[str, Any], details: dict[str, dict[str, Any] | None]) -> dict[str, Any]:
    """Return the step-3 JSON schema; filters are limited to real "열=값" pairs so they cannot be invented."""
    number_names = _column_names_of_kind(scenario, "number")
    event_item = {
        "type": "object",
        "properties": {
            "title": {"type": "string", "minLength": 4, "maxLength": 40},
            "kind": {"type": "string", "enum": list(EVENT_KINDS_FOR_LLM)},
            "filter": {"type": "string", "enum": filter_options(scenario, details)},
            "metric_column": {"type": "string", "enum": number_names + [""]},
            "factor": {"type": "number"},
            "start_day": {"type": "integer", "minimum": EVENT_EARLIEST_DAY, "maximum": EVENT_END_LIMIT_DAY - 1},
            "days": {"type": "integer", "minimum": 1, "maximum": 14},
        },
        "required": ["title", "kind", "filter", "metric_column", "factor", "start_day", "days"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"events": {"type": "array", "minItems": 2, "maxItems": 3, "items": event_item}},
        "required": ["events"],
        "additionalProperties": False,
    }


# ---------------------------------------------------------------- validators (pure code)


def repair_scenario(scenario: Any) -> list[str]:
    """Drop column names that repeat id_column or date_column (code adds those itself); return what was fixed."""
    if not isinstance(scenario, dict):
        return []
    reserved_names = {str(scenario.get("id_column", "")).strip(), str(scenario.get("date_column", "")).strip()}
    fixes = []
    for list_key in SCENARIO_COLUMN_LISTS:
        names = scenario.get(list_key)
        if not isinstance(names, list):
            continue
        kept_names = []
        for column_name in names:
            if str(column_name).strip() in reserved_names:
                fixes.append(f"{list_key}에 다시 쓴 id·날짜 열 '{str(column_name).strip()}'을 코드가 뺐습니다.")
                continue
            kept_names.append(column_name)
        scenario[list_key] = kept_names
    return fixes


def scenario_columns(scenario: dict[str, Any]) -> list[dict[str, str]]:
    """Return the step-1 column names as [{name, kind}] in category, number, text order."""
    columns = []
    for list_key, kind in zip(SCENARIO_COLUMN_LISTS, ("category", "number", "text")):
        names = scenario.get(list_key)
        for column_name in names if isinstance(names, list) else []:
            columns.append({"name": str(column_name).strip(), "kind": kind})
    return columns


def scenario_issues(scenario: Any) -> list[str]:
    """Return Korean issues in a step-1 answer (empty list when it is usable)."""
    if not isinstance(scenario, dict):
        return ["JSON 객체로 답해야 합니다."]
    issues: list[str] = []
    id_column = str(scenario.get("id_column", "")).strip()
    date_column = str(scenario.get("date_column", "")).strip()
    if id_column and id_column == date_column:
        issues.append("id_column과 date_column은 서로 다른 이름이어야 합니다.")
    columns = scenario_columns(scenario)
    seen_names: set[str] = {id_column, date_column}
    kinds: list[str] = []
    for column in columns:
        column_name = column["name"]
        if not column_name:
            issues.append("열 목록에 이름이 빈 열이 있습니다.")
            continue
        if column_name in {id_column, date_column}:
            issues.append(f"열 '{column_name}'은 id_column·date_column과 같습니다. 열 목록에서 빼세요(코드가 자동으로 넣습니다).")
        elif column_name in seen_names:
            issues.append(f"열 '{column_name}'이 두 번 나옵니다(세 열 목록을 통틀어). 하나를 빼거나 다른 열로 바꾸세요.")
        seen_names.add(column_name)
        kinds.append(column["kind"])
    if "category" not in kinds:
        issues.append("category_columns에 정해진 값 중 하나가 들어가는 열(예: 지역·상품군)이 1개 이상 있어야 합니다.")
    if "number" not in kinds:
        issues.append("number_columns에 수치 열(예: 수량·금액)이 1개 이상 있어야 합니다.")
    if issues:
        return issues
    skeleton = assemble_blueprint("", scenario, {column["name"]: None for column in columns}, [])
    for column_payload in skeleton["tables"][0]["columns"]:
        if column_payload["kind"] == "category":
            column_payload["values"] = {"값": 1}
        elif column_payload["kind"] == "number":
            column_payload.update({"mean": 1, "sd": 0, "min": 0, "max": 2})
        elif column_payload["kind"] == "text":
            column_payload["samples"] = ["예시"]
    return _normalize_issues(skeleton)


def repair_column_detail(column_name: str, column_kind: str, detail: Any) -> list[str]:
    """Merge repeated category values and drop repeated text samples in place; return what was fixed."""
    if not isinstance(detail, dict):
        return []
    fixes: list[str] = []
    if column_kind == "category" and isinstance(detail.get("values"), list):
        merged: dict[str, dict[str, Any]] = {}
        for pair in detail["values"]:
            if not isinstance(pair, dict):
                continue
            label = str(pair.get("value", "")).strip()
            if label in merged:
                merged[label]["weight"] = (merged[label].get("weight") or 0) + (pair.get("weight") or 0)
                fixes.append(f"열 '{column_name}'의 겹친 값 '{label}'을 코드가 하나로 합쳤습니다.")
            else:
                merged[label] = {"value": label, "weight": pair.get("weight")}
        detail["values"] = list(merged.values())
    if column_kind == "text" and isinstance(detail.get("samples"), list):
        unique_samples = list(dict.fromkeys(str(text).strip() for text in detail["samples"]))
        if len(unique_samples) < len(detail["samples"]):
            fixes.append(f"열 '{column_name}'의 겹친 글 {len(detail['samples']) - len(unique_samples)}개를 코드가 뺐습니다.")
        detail["samples"] = unique_samples
    return fixes


def column_detail_issues(column_name: str, column_kind: str, detail: Any) -> list[str]:
    """Return Korean issues in a step-2 answer for one column."""
    if not isinstance(detail, dict):
        return ["JSON 객체로 답해야 합니다."]
    issues: list[str] = []
    if column_kind == "category":
        labels = [str(pair.get("value", "")).strip() for pair in detail.get("values", []) if isinstance(pair, dict)]
        duplicates = sorted({label for label in labels if labels.count(label) > 1})
        if duplicates:
            issues.append(f"values에 같은 값이 두 번 이상 나옵니다: {', '.join(duplicates)}. 값은 모두 달라야 합니다.")
        if len(set(labels) - {""}) < 2:
            issues.append("values에는 서로 다른 값이 2개 이상 있어야 합니다.")
    elif column_kind == "number":
        mean, sd, minimum, maximum = (detail.get(key) for key in ("mean", "sd", "min", "max"))
        if all(isinstance(value, (int, float)) for value in (mean, sd, minimum, maximum)):
            if minimum >= maximum:
                issues.append(f"min({minimum})이 max({maximum})보다 작아야 합니다.")
            elif not minimum <= mean <= maximum:
                issues.append(f"mean({mean})이 min({minimum})~max({maximum}) 사이에 있어야 합니다.")
            if sd <= 0:
                issues.append(f"sd(표준편차, 지금 {sd})는 0보다 커야 합니다. 값이 모두 같으면 데이터가 아닙니다.")
            elif minimum < maximum and sd > maximum - minimum:
                issues.append(f"sd({sd})가 범위 max-min({maximum - minimum})보다 큽니다. 더 작게 하세요.")
    elif column_kind == "text":
        samples = [str(text).strip() for text in detail.get("samples", [])]
        if len(set(samples)) < len(samples):
            issues.append("samples에 같은 글이 두 번 이상 나옵니다. 모두 다르게 쓰세요.")
    if issues:
        return issues
    probe = {
        "name": "probe",
        "start_date": DRAFT_START_DATE.isoformat(),
        "days": DRAFT_DAYS,
        "tables": [
            {
                "name": "probe",
                "kind": "fact",
                "daily": {"base": 10},
                "date_column": {"name": "__probe_date__"},
                "columns": [_column_payload(column_name, column_kind, detail)],
            }
        ],
    }
    return _normalize_issues(probe)


def event_issues(
    events: list[dict[str, Any]],
    scenario: dict[str, Any],
    details: dict[str, dict[str, Any] | None],
    *,
    topic: str = "",
    check_dataset: bool = True,
) -> list[str]:
    """Return Korean issues in a step-3 answer, in the LLM's own terms (start_day, filter)."""
    issues: list[str] = []
    allowed_filters = filter_options(scenario, details)
    number_names = _column_names_of_kind(scenario, "number")
    if not 2 <= len(events) <= 3:
        issues.append(f"사건은 2~3개여야 합니다(지금 {len(events)}개).")
    for index, event in enumerate(events, start=1):
        label = f"사건 {index}"
        kind = event.get("kind")
        factor = event.get("factor")
        if kind in ("volume", "metric") and isinstance(factor, (int, float)):
            if not 0.05 <= factor <= 20:
                issues.append(f"{label}의 factor({factor})는 0.05~20 사이여야 합니다.")
            elif 0.8 <= factor <= 1.2:
                issues.append(
                    f"{label}의 factor({factor})가 1에 너무 가깝습니다. "
                    "줄이는 사건이면 0.5처럼 0.8 미만, 늘리는 사건이면 2.0처럼 1.2 초과로 바꾸세요."
                )
        if kind == "metric" and event.get("metric_column") not in number_names:
            issues.append(f"{label}은 metric이라 metric_column에 number 열 이름을 써야 합니다. 가능한 열: {', '.join(number_names)}")
        if event.get("filter") not in allowed_filters:
            issues.append(f"{label}의 filter '{event.get('filter')}'는 고를 수 있는 값이 아닙니다. 가능한 값: {', '.join(allowed_filters)}")
        start_day = event.get("start_day")
        event_days = event.get("days")
        if isinstance(start_day, int) and isinstance(event_days, int):
            if start_day < EVENT_EARLIEST_DAY:
                issues.append(f"{label}의 start_day({start_day})는 {EVENT_EARLIEST_DAY} 이상이어야 합니다.")
            if start_day + event_days > EVENT_END_LIMIT_DAY:
                issues.append(
                    f"{label}은 {EVENT_END_LIMIT_DAY}일째 전에 끝나야 합니다"
                    f"(start_day {start_day} + days {event_days} = {start_day + event_days})."
                )
    if issues or not check_dataset:
        return issues
    blueprint = assemble_blueprint(topic, scenario, details, events)
    remaining_issues, _ = final_check(blueprint)
    return remaining_issues


def final_check(blueprint: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    """Validate an assembled blueprint, generate it and return (issues, event measurements)."""
    issues = _normalize_issues(blueprint)
    if issues:
        return issues, []
    try:
        dataset = generate_dataset(blueprint)
    except GenerationError as error:
        return [error.user_message], []
    measurements = measure_events(dataset)
    for index, measurement in enumerate(measurements, start=1):
        if not measurement["detectable"]:
            measured = measurement["measured_ratio"]
            issues.append(
                f"사건 {index} '{measurement['title']}'이 만들어진 데이터에서 거의 보이지 않습니다"
                f"(기대 x{measurement['expected_ratio']}, 실측 x{measured}). "
                "factor를 1에서 더 멀게 하거나, 기간을 늘리거나, 더 흔한 값의 filter를 고르세요."
            )
    return issues, measurements


# ---------------------------------------------------------------- assembly (pure code)


def assemble_blueprint(
    topic: str,
    scenario: dict[str, Any],
    details: dict[str, dict[str, Any] | None],
    events: list[dict[str, Any]],
    *,
    description: str = "",
) -> dict[str, Any]:
    """Build a full blueprint dict from the three step answers plus code defaults."""
    table_name = str(scenario.get("table_name", "")).strip()
    id_column = {
        "name": str(scenario.get("id_column", "")).strip(),
        "kind": "id",
        "prefix": f"{table_name[:3].upper()}-" if table_name else "",
        "start": 100001,
    }
    columns = [id_column]
    for column in scenario_columns(scenario):
        column_name = column["name"]
        columns.append(_column_payload(column_name, column.get("kind"), details.get(column_name)))
    fact_table = {
        "name": table_name,
        "title": str(scenario.get("title", "")).strip(),
        "kind": "fact",
        "daily": {
            "base": scenario.get("daily_rows"),
            "weekday_factors": list(WEEKLY_PATTERNS.get(scenario.get("weekly_pattern"), WEEKLY_PATTERNS["비슷함"])),
            "trend_percent_per_week": 0.3,
            "noise_percent": 8,
        },
        "date_column": {"name": str(scenario.get("date_column", "")).strip(), "format": DRAFT_DATE_FORMAT},
        "columns": columns,
    }
    return {
        "name": str(scenario.get("name", "")).strip(),
        "title": f"[LLM 초안] {str(scenario.get('title', '')).strip()}",
        "description": description or f"로컬 LLM이 주제 '{topic}'로 쓴 초안",
        "seed": zlib.crc32(topic.encode("utf-8")) % 100_000,
        "start_date": DRAFT_START_DATE.isoformat(),
        "days": DRAFT_DAYS,
        "tables": [fact_table],
        "events": [_event_payload(index, event, table_name) for index, event in enumerate(events, start=1)],
        "forecast": {"table": table_name, "holdout_days": DRAFT_HOLDOUT_DAYS},
    }


def _column_payload(column_name: str, column_kind: Any, detail: dict[str, Any] | None) -> dict[str, Any]:
    payload: dict[str, Any] = {"name": column_name, "kind": column_kind}
    if not isinstance(detail, dict):
        return payload
    if column_kind == "category":
        values: dict[str, Any] = {}
        for pair in detail.get("values", []):
            if isinstance(pair, dict):
                label = str(pair.get("value", "")).strip()
                values[label] = values.get(label, 0) + (pair.get("weight") or 0)
        payload["values"] = values
    elif column_kind == "number":
        payload.update({key: detail.get(key) for key in ("mean", "sd", "min", "max", "decimals")})
        payload["distribution"] = "normal"
    elif column_kind == "text":
        payload["samples"] = [str(text).strip() for text in detail.get("samples", [])]
    return payload


def _event_payload(index: int, event: dict[str, Any], table_name: str) -> dict[str, Any]:
    filter_text = str(event.get("filter", ALL_ROWS_FILTER)).strip()
    filter_column, _, filter_value = filter_text.partition("=")
    start_day = event.get("start_day") if isinstance(event.get("start_day"), int) else 0
    payload: dict[str, Any] = {
        "id": f"E{index}",
        "title": str(event.get("title", "")).strip() or f"사건 {index}",
        "kind": event.get("kind"),
        "table": table_name,
        "start": (DRAFT_START_DATE + timedelta(days=start_day)).isoformat(),
        "days": event.get("days"),
        "filter": {filter_column: filter_value} if filter_text != ALL_ROWS_FILTER and filter_value else {},
    }
    if event.get("kind") == "drop":
        payload["percent"] = 100
    else:
        payload["factor"] = event.get("factor")
    if event.get("kind") == "metric":
        payload["column"] = event.get("metric_column")
    return payload


# ---------------------------------------------------------------- prompts


def _messages(topic: str, request: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"주제: {topic}\n\n{request}"},
    ]


def _scenario_request() -> str:
    return (
        "1단계: 표의 뼈대를 정하세요.\n"
        "- name: 데이터 세트 영어 이름(소문자·숫자·밑줄, 예: warehouse_outbound)\n"
        "- title: 한국어 제목(20자 안팎)\n"
        "- table_name: 표 영어 이름(예: shipments)\n"
        "- id_column: 한 행을 구분하는 번호 열의 한국어 이름(예: 출고번호)\n"
        "- date_column: 날짜 열의 한국어 이름(예: 출고일시)\n"
        "- daily_rows: 하루 평균 행 수(20~1000)\n"
        f"- weekly_pattern: {' / '.join(WEEKLY_PATTERNS)} 중 하나\n"
        "- 나머지 열의 한국어 이름을 종류별로 나눠 쓰세요. id_column·date_column은 다시 쓰지 않습니다.\n"
        "  - category_columns: 정해진 값 중 하나가 들어가는 열 1~3개(예: 센터, 상품군, 상태)\n"
        "  - number_columns: 수치 열 1~3개(예: 수량, 금액)\n"
        "  - text_columns: 짧은 글 열 0~1개(예: 메모)"
    )


def _column_request(scenario: dict[str, Any], column_name: str, column_kind: str) -> str:
    column_list = ", ".join(f"{column['name']}({column['kind']})" for column in scenario_columns(scenario))
    header = f"표: {scenario['title']} / 열: {column_list}\n\n2단계: 열 '{column_name}'({column_kind})의 세부를 정하세요.\n"
    if column_kind == "category":
        return header + (
            "- values: 이 열에 나올 값 2~6개와 weight(비중, 1~100 정수, 자주 나오는 값일수록 크게).\n"
            "- 값은 모두 다르게, 짧은 한국어로 쓰세요."
        )
    if column_kind == "number":
        return header + (
            "- mean(평균), min(최솟값), max(최댓값): min < mean < max, 열 이름과 단위에 맞게 현실적으로.\n"
            "- sd(표준편차): 0보다 크고 max-min보다 작게.\n"
            "- decimals: 소수 자리 수(0~2). 개수·건수면 0."
        )
    return header + "- samples: 이 열에 들어갈 짧은 한국어 글 예시 3~5개(각 25자 이내, 모두 다르게)."


def _events_request(scenario: dict[str, Any], details: dict[str, dict[str, Any] | None]) -> str:
    number_names = _column_names_of_kind(scenario, "number")
    last_start_day = EVENT_END_LIMIT_DAY - 1
    options = filter_options(scenario, details)
    example_filter = options[1] if len(options) > 1 else ALL_ROWS_FILTER
    example_title = f"{example_filter.partition('=')[2] or '전체'} 3일간 건수 3배"
    return (
        f"표: {scenario['title']}\n"
        f"3단계: 데이터에 숨길 사건 2~3개를 정하세요. 나중에 분석 에이전트가 데이터만 보고 찾아낼 '정답'입니다.\n"
        f"- 데이터 기간은 0일째({DRAFT_START_DATE.isoformat()})부터 {DRAFT_DAYS}일입니다.\n"
        f"- start_day는 {EVENT_EARLIEST_DAY}~{last_start_day}, start_day + days는 {EVENT_END_LIMIT_DAY} 이하. days는 1~14.\n"
        "- kind:\n"
        "  - volume: 조건에 맞는 행 수가 factor배가 됩니다(예: 3.0 급증, 0.4 급감).\n"
        "  - metric: 조건에 맞는 행의 숫자 열(metric_column)이 factor배가 됩니다.\n"
        "  - drop: 조건에 맞는 행이 기록에서 빠집니다(factor는 1로 두세요).\n"
        "- volume·metric의 factor는 0.8 미만이거나 1.2 초과.\n"
        f"- filter: 사건이 일어나는 조건. 다음 중 하나: {', '.join(options)}\n"
        "- metric이 아니면 metric_column은 빈 문자열.\n"
        f"- title: 사람이 읽는 사건 설명(예: '{example_title}'). kind·factor·기간과 맞게 쓰세요.\n"
        f"number 열: {', '.join(number_names)}"
    )


# ---------------------------------------------------------------- helpers


def filter_options(scenario: dict[str, Any], details: dict[str, dict[str, Any] | None]) -> list[str]:
    """Return the event filters the LLM may pick: "전체" plus every "열=값" pair of the category columns."""
    options = [ALL_ROWS_FILTER]
    for column_name, values in _category_values(scenario, details).items():
        options.extend(f"{column_name}={value}" for value in values)
    return options


def _events_of(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict) and isinstance(data.get("events"), list):
        return [event for event in data["events"] if isinstance(event, dict)]
    return []


def _column_names_of_kind(scenario: dict[str, Any], kind: str) -> list[str]:
    return [column["name"] for column in scenario_columns(scenario) if column["kind"] == kind]


def _category_values(scenario: dict[str, Any], details: dict[str, dict[str, Any] | None]) -> dict[str, list[str]]:
    values_by_column: dict[str, list[str]] = {}
    for column_name in _column_names_of_kind(scenario, "category"):
        detail = details.get(column_name) or {}
        labels = [str(pair.get("value", "")).strip() for pair in detail.get("values", []) if isinstance(pair, dict)]
        values_by_column[column_name] = list(dict.fromkeys(label for label in labels if label))
    return values_by_column


def _normalize_issues(payload: dict[str, Any]) -> list[str]:
    try:
        normalize_blueprint(payload)
    except BlueprintError as error:
        numbered_lines = (error.detail or error.user_message).splitlines()
        return [line.split(". ", 1)[1] if ". " in line and line.split(". ", 1)[0].isdigit() else line for line in numbered_lines]
    return []


def describe_result(result: DraftResult) -> str:
    """Return a short Korean summary of a draft result for the console."""
    status = "통과" if result.success else "실패(남은 문제 있음)"
    lines = [f"설계도 초안 '{result.name}': {status}, LLM 답 {result.total_attempts}회"]
    lines.extend(f"  코드가 고친 것: {fix}" for fix in result.code_fixes)
    for step_name, attempts in result.step_attempts.items():
        mark = " ← 상한 도달" if step_name in result.failed_steps else ""
        lines.append(f"  {step_name}: {attempts}회{mark}")
    for issue in result.remaining_issues:
        lines.append(f"  남은 문제: {issue}")
    return "\n".join(lines)


def draft_result_payload(result: DraftResult) -> dict[str, Any]:
    """Return the machine-readable part of a draft result for result.json."""
    return {
        "topic": result.topic,
        "name": result.name,
        "success": result.success,
        "attempts": result.total_attempts,
        "step_attempts": result.step_attempts,
        "failed_steps": result.failed_steps,
        "remaining_issues": result.remaining_issues,
        "code_fixes": result.code_fixes,
        "events": result.event_checks,
    }
