"""
Local LLM Lab - Forecast LLM Steps

역할:
- 예측 앱에서 LLM이 판단하는 네 단계의 JSON 스키마, 지시문, 코드 검증, 대체값을 모은다(D-004, D-008).
  1. choose_target: 예측할 표와 날짜 열(합계 모드면 수치 열) 고르기
  2. choose_methods: 시계열 성격 판단, 후보 방법 2~4개와 설정, 이상한 날 제외 여부
  3. explain_result: 코드가 계산한 숫자로 한국어 설명 3줄
  4. direct_forecast: 비교 시연. 최근 8주 값을 보고 다음 날들의 숫자를 LLM이 직접 쓴다

중요 정책:
- LLM 답은 짧게 받는다. 이 PC CPU에서 시간 대부분은 답 쓰기다(00_speed.md). reason·설명 길이를 스키마로 묶는다.
- 검증에 끝내 실패하면 코드 기본값으로 대체하고 fallback=True로 남긴다. 실패를 숨기지 않는다.
- 설명 3줄의 숫자는 코드가 준 숫자와 맞아야 한다. 지어낸 숫자는 고칠 곳으로 돌려준다.
- 설정이 없는 방법에 붙은 설정(예: naive의 k)은 해가 없으므로 재시도하지 않고 버린 뒤 ignored_params로 남긴다.
  실측에서 2B는 같은 피드백을 3번 받고도 고치지 못했고, 4B도 재시도에 약 50초를 썼다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from llm_lab.apps.forecast.backtest import Candidate
from llm_lab.apps.forecast.methods import METHOD_NAMES, PARAM_RULES, ForecastError, method_menu_text, validate_params
from llm_lab.apps.forecast.series import WEEKDAY_NAMES
from llm_lab.core.agent import RunLog, ask_json
from llm_lab.core.llm import LocalLLM
from llm_lab.core.table import Table, date_column_candidates

SYSTEM_PROMPT = (
    "당신은 하루 단위 수요 예측을 돕는 분석 보조자입니다. 계산은 프로그램이 하고, 당신은 판단만 합니다. "
    "요청한 JSON만 줄바꿈·들여쓰기 없이 한 줄로 답하고, 글은 한국어로 짧게 씁니다."
)
MIN_SERIES_DAYS = 35
DIRECT_HISTORY_WEEKS = 8
EXPLANATION_LINES = 3
EXPLANATION_MAX_CHARS = 90
FOREIGN_SCRIPT_PATTERN = re.compile(r"[぀-ヿ一-鿿]")
HANGUL_PATTERN = re.compile(r"[가-힣]")
NUMBER_PATTERN = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
DEFAULT_CANDIDATES = (
    Candidate("seasonal_naive", {}),
    Candidate("weekday_profile_with_trend", {"weeks": 4, "trend": True}),
    Candidate("holt_winters", {"alpha": 0.3, "beta": 0.05, "gamma": 0.3}),
)


@dataclass(frozen=True)
class TargetChoice:
    """Table, date column and optional measure to forecast."""

    table: str
    date_column: str
    measure: str | None
    ok: bool
    attempts: int
    fallback: bool = False
    issues: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class MethodChoice:
    """LLM judgement of the series and the candidates that passed validation."""

    weekly_pattern: bool | None
    trend: str
    exclude_anomalies: bool
    reason: str
    candidates: list[Candidate]
    ok: bool
    attempts: int
    fallback: bool = False
    issues: list[str] = field(default_factory=list)
    llm_candidates: list[dict[str, Any]] = field(default_factory=list)
    ignored_params: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DirectForecast:
    """Numbers the LLM wrote directly, or None values when it failed."""

    values: list[float] | None
    ok: bool
    attempts: int
    issues: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Explanation:
    """Three Korean lines that explain the result."""

    lines: list[str]
    ok: bool
    attempts: int
    fallback: bool = False
    issues: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- 1. 대상 고르기


def target_schema(tables: dict[str, Table], *, allow_measure: bool) -> dict[str, Any]:
    """Return the JSON schema of the target step; measure exists only in sum mode."""
    properties: dict[str, Any] = {
        "table": {"type": "string", "enum": list(tables)},
        "date_column": {"type": "string", "maxLength": 40},
    }
    required = ["table", "date_column"]
    if allow_measure:
        properties["measure"] = {"type": "string", "maxLength": 40}
        required.append("measure")
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


def validate_target(data: Any, tables: dict[str, Table], *, allow_measure: bool) -> list[str]:
    """Return Korean issues for a target choice; code checks that the date column really parses."""
    if not isinstance(data, dict):
        return ["JSON 객체로 답하세요."]
    table = tables.get(data.get("table"))
    if table is None:
        return [f"표 '{data.get('table')}'가 없습니다. 있는 표: {', '.join(tables)}"]
    issues = []
    date_column = data.get("date_column")
    candidates = date_column_candidates(table)
    if date_column not in table.columns:
        issues.append(f"표 {table.name}에 열 '{date_column}'이 없습니다. 있는 열: {', '.join(table.columns)}")
    elif date_column not in candidates:
        issues.append(f"'{date_column}' 값은 날짜로 읽히지 않습니다.")
    if not candidates:
        issues.append(f"표 {table.name}에는 날짜로 읽히는 열이 없습니다. 날짜마다 행이 쌓이는 표를 고르세요.")
    elif date_column not in candidates:
        issues.append(f"표 {table.name}에서 날짜로 읽히는 열: {', '.join(candidates)}")
    if allow_measure:
        issues.extend(_measure_issues(data.get("measure"), table, date_column))
    return issues


def choose_target(
    llm: LocalLLM, log: RunLog, tables: dict[str, Table], profile: str, *, allow_measure: bool
) -> TargetChoice:
    """Ask the LLM which table and date column to forecast, falling back to the largest dated table."""
    goal = (
        "하루 단위 합계를 예측할 수치 열(measure)도 고르세요. 금액·수량처럼 더해서 의미 있는 숫자 열이어야 합니다."
        if allow_measure
        else "예측할 값은 '하루에 쌓이는 행 수'입니다."
    )
    user_prompt = (
        f"아래는 입력 표 요약입니다.\n{profile}\n\n"
        f"날짜마다 기록이 쌓이는 표(주문·티켓 같은 사건 기록)와 그 표의 날짜 열을 고르세요. {goal}\n"
        "열 이름은 요약에 적힌 그대로 쓰세요."
    )
    result = ask_json(
        llm,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        schema=target_schema(tables, allow_measure=allow_measure),
        log=log,
        step="target",
        validate=lambda data: validate_target(data, tables, allow_measure=allow_measure),
        max_tokens=80,
    )
    if result.ok:
        return TargetChoice(
            table=result.data["table"],
            date_column=result.data["date_column"],
            measure=result.data.get("measure") if allow_measure else None,
            ok=True,
            attempts=result.attempts,
        )
    table_name, date_column, measure = fallback_target(tables, allow_measure=allow_measure)
    log.record("target.fallback", table=table_name, date_column=date_column, measure=measure)
    return TargetChoice(
        table=table_name, date_column=date_column, measure=measure, ok=False, attempts=result.attempts, fallback=True, issues=result.issues
    )


def fallback_target(tables: dict[str, Table], *, allow_measure: bool) -> tuple[str, str, str | None]:
    """Return the dated table with the most rows, its first date column and (in sum mode) a numeric column."""
    dated = [(len(table.rows), name, date_column_candidates(table)) for name, table in tables.items()]
    dated = [item for item in dated if item[2]]
    if not dated:
        raise ForecastError("날짜로 읽히는 열이 있는 표가 없어 예측할 수 없습니다.")
    _, table_name, candidates = max(dated)
    measure = None
    if allow_measure:
        table = tables[table_name]
        measure = next((name for name in table.columns if not _measure_issues(name, table, candidates[0])), None)
    return table_name, candidates[0], measure


def _measure_issues(measure: Any, table: Table, date_column: Any) -> list[str]:
    if not isinstance(measure, str) or measure not in table.columns:
        return [f"표 {table.name}에 수치 열 '{measure}'이 없습니다. 있는 열: {', '.join(table.columns)}"]
    if measure == date_column:
        return ["날짜 열은 합계 대상이 될 수 없습니다."]
    values = [row[measure] for row in table.rows[:2000] if row[measure] is not None]
    if not values or not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
        return [f"'{measure}'는 숫자 열이 아니라 합계를 낼 수 없습니다."]
    if all(isinstance(value, int) for value in values) and len(set(values)) == len(values):
        return [f"'{measure}'는 행마다 값이 다른 정수라 번호(식별자)로 보입니다. 더하면 의미가 없습니다."]
    return []


# ---------------------------------------------------------------- 2. 방법 고르기


def method_schema() -> dict[str, Any]:
    """Return the JSON schema of the method step."""
    param_properties: dict[str, Any] = {}
    for rules in PARAM_RULES.values():
        for rule in rules:
            param_properties[rule.name] = {"type": "boolean"} if rule.kind == "bool" else {"type": "integer" if rule.kind == "int" else "number"}
    return {
        "type": "object",
        "properties": {
            "weekly_pattern": {"type": "boolean"},
            "trend": {"type": "string", "enum": ["상승", "하락", "없음"]},
            "exclude_anomalies": {"type": "boolean"},
            "candidates": {
                "type": "array",
                "minItems": 2,
                "maxItems": 4,
                "items": {
                    "type": "object",
                    "properties": {
                        "method": {"type": "string", "enum": list(METHOD_NAMES)},
                        "params": {"type": "object", "properties": param_properties, "additionalProperties": False},
                    },
                    "required": ["method", "params"],
                    "additionalProperties": False,
                },
            },
            "reason": {"type": "string", "maxLength": 100},
        },
        "required": ["weekly_pattern", "trend", "exclude_anomalies", "candidates", "reason"],
        "additionalProperties": False,
    }


def validate_methods(data: Any, *, history_length: int) -> list[str]:
    """Return Korean issues for the method step: every candidate must run on the training days."""
    if not isinstance(data, dict) or not isinstance(data.get("candidates"), list):
        return ["candidates 목록이 있는 JSON 객체로 답하세요."]
    candidates = data["candidates"]
    issues = []
    if not 2 <= len(candidates) <= 4:
        issues.append(f"후보는 2~4개여야 합니다(지금 {len(candidates)}개).")
    seen: set[str] = set()
    for number, item in enumerate(candidates, start=1):
        if not isinstance(item, dict):
            issues.append(f"후보 {number}: method와 params가 있는 객체여야 합니다.")
            continue
        method_name = item.get("method")
        params, _ = known_params(method_name, item.get("params"))
        for issue in validate_params(method_name, params, history_length=history_length):
            issues.append(f"후보 {number}: {issue}")
        key = f"{method_name}{sorted(params.items()) if isinstance(params, dict) else params}"
        if key in seen:
            issues.append(f"후보 {number}: 앞 후보와 방법·설정이 똑같습니다. 다른 방법이나 설정을 고르세요.")
        seen.add(key)
    return issues


def choose_methods(llm: LocalLLM, log: RunLog, summary_prompt: str, *, history_length: int) -> MethodChoice:
    """Ask the LLM to judge the series and pick 2-4 candidates; keep valid ones and top up with defaults."""
    user_prompt = (
        f"하루 값 시계열 요약입니다.\n{summary_prompt}\n\n"
        f"방법 메뉴(이 안에서만 고르세요):\n{method_menu_text()}\n\n"
        f"할 일: 요일 주기(weekly_pattern)와 추세(trend)를 판단하고, 잘 맞을 것 같은 후보 2~4개를 좋은 순서로 고르세요. "
        f"메뉴에 적힌 설정은 모두 params에 넣고 범위를 지키세요. 맞춤에 쓸 수 있는 날은 {history_length}일입니다. "
        "이상한 날을 맞춤에서 뺄지(exclude_anomalies) 정하세요. reason은 한 문장."
    )
    result = ask_json(
        llm,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        schema=method_schema(),
        log=log,
        step="methods",
        validate=lambda data: validate_methods(data, history_length=history_length),
        max_tokens=260,
    )
    data = result.data if isinstance(result.data, dict) else {}
    raw_candidates = data.get("candidates") if isinstance(data.get("candidates"), list) else []
    valid = valid_candidates(raw_candidates, history_length=history_length)
    fallback = len(valid) < 2
    if fallback:
        for default in DEFAULT_CANDIDATES:
            if len(valid) >= 2:
                break
            if default not in valid:
                valid.append(default)
        log.record("methods.fallback", kept=[candidate.label for candidate in valid])
    return MethodChoice(
        weekly_pattern=data.get("weekly_pattern") if isinstance(data.get("weekly_pattern"), bool) else None,
        trend=str(data.get("trend") or "알 수 없음"),
        exclude_anomalies=bool(data.get("exclude_anomalies")),
        reason=str(data.get("reason") or ""),
        candidates=valid,
        ok=result.ok,
        attempts=result.attempts,
        fallback=fallback,
        issues=result.issues,
        llm_candidates=[item for item in raw_candidates if isinstance(item, dict)],
        ignored_params=[
            f"{item.get('method')}.{name}" for item in raw_candidates if isinstance(item, dict) for name in known_params(item.get("method"), item.get("params"))[1]
        ],
    )


def known_params(method_name: Any, params: Any) -> tuple[Any, list[str]]:
    """Drop settings the method does not have; return (params, dropped names). Non-dict params pass through for validation."""
    if params is None:
        return {}, []
    if not isinstance(params, dict) or method_name not in PARAM_RULES:
        return params, []
    allowed_names = {rule.name for rule in PARAM_RULES[method_name]}
    kept = {name: value for name, value in params.items() if name in allowed_names}
    return kept, sorted(set(params) - allowed_names)


def valid_candidates(raw_candidates: list[Any], *, history_length: int) -> list[Candidate]:
    """Return unique candidates whose method and params pass validation, in the LLM's order."""
    kept: list[Candidate] = []
    for item in raw_candidates:
        if not isinstance(item, dict):
            continue
        params, _ = known_params(item.get("method"), item.get("params"))
        if not isinstance(params, dict) or validate_params(item.get("method"), params, history_length=history_length):
            continue
        candidate = Candidate(str(item["method"]), dict(params))
        if candidate not in kept:
            kept.append(candidate)
    return kept


# ---------------------------------------------------------------- 3. 설명 3줄


def explanation_schema() -> dict[str, Any]:
    """Return the JSON schema of the explanation step."""
    return {
        "type": "object",
        "properties": {
            "lines": {
                "type": "array",
                "minItems": EXPLANATION_LINES,
                "maxItems": EXPLANATION_LINES,
                "items": {"type": "string", "maxLength": EXPLANATION_MAX_CHARS},
            }
        },
        "required": ["lines"],
        "additionalProperties": False,
    }


def validate_explanation(data: Any, allowed_numbers: list[float]) -> list[str]:
    """Return Korean issues: lines must be Korean, free of Chinese/Japanese script, and use only given numbers."""
    if not isinstance(data, dict) or not isinstance(data.get("lines"), list):
        return ["lines 목록이 있는 JSON 객체로 답하세요."]
    issues = []
    for number, line in enumerate(data["lines"], start=1):
        if not isinstance(line, str) or not HANGUL_PATTERN.search(line):
            issues.append(f"{number}번째 줄을 한국어 문장으로 쓰세요.")
            continue
        if FOREIGN_SCRIPT_PATTERN.search(line):
            issues.append(f"{number}번째 줄에 한자·일본 문자가 섞였습니다. 한국어로만 쓰세요.")
        unknown = [text for text in NUMBER_PATTERN.findall(line) if not _number_allowed(text, allowed_numbers)]
        if unknown:
            issues.append(f"{number}번째 줄의 숫자 {', '.join(unknown)}는 주어진 숫자에 없습니다. 주어진 숫자만 쓰세요.")
    return issues


def explain_result(llm: LocalLLM, log: RunLog, facts: dict[str, Any], allowed_numbers: list[float]) -> Explanation:
    """Ask for a three-line Korean explanation from code-computed facts, or fall back to a template."""
    facts_text = "\n".join(f"- {name}: {value}" for name, value in facts.items())
    user_prompt = (
        f"예측 결과입니다(모두 프로그램이 계산한 숫자).\n{facts_text}\n\n"
        f"이 결과를 업무 담당자에게 한국어 {EXPLANATION_LINES}줄로 설명하세요. "
        "1줄: 고른 방법과 이유(검증 오차), 2줄: 앞으로의 예측 수준, 3줄: 주의할 점. "
        f"숫자는 위에 있는 것만 그대로 쓰고, 한 줄은 {EXPLANATION_MAX_CHARS}자 이내."
    )
    result = ask_json(
        llm,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        schema=explanation_schema(),
        log=log,
        step="explain",
        validate=lambda data: validate_explanation(data, allowed_numbers),
        max_attempts=2,
        max_tokens=320,
    )
    if result.ok:
        return Explanation(lines=list(result.data["lines"]), ok=True, attempts=result.attempts)
    log.record("explain.fallback")
    return Explanation(lines=fallback_explanation(facts), ok=False, attempts=result.attempts, fallback=True, issues=result.issues)


def fallback_explanation(facts: dict[str, Any]) -> list[str]:
    """Return a code-written three-line explanation used when the LLM fails validation."""
    return [
        f"검증 오차가 가장 작은 {facts.get('고른 방법')}을 골랐습니다(최근 14일 검증 MAPE {facts.get('고른 방법 검증 MAPE(%)')}%).",
        f"앞으로 {facts.get('예측 일수')}일 하루 평균 {facts.get('예측 하루 평균')}으로, 최근 14일 평균 {facts.get('최근 14일 하루 평균')}과 비교됩니다.",
        "이 설명은 LLM 설명이 검증을 통과하지 못해 프로그램이 대신 썼습니다. 특이 일정이 있으면 따로 반영하세요.",
    ]


def _number_allowed(text: str, allowed_numbers: list[float]) -> bool:
    value = float(text.replace(",", ""))
    if value.is_integer() and value <= 31:
        return True
    return any(abs(value - allowed) <= max(0.06, 0.01 * abs(allowed)) for allowed in allowed_numbers)


# ---------------------------------------------------------------- 4. LLM 직접 예측 (비교 시연)


def direct_schema(horizon: int) -> dict[str, Any]:
    """Return the JSON schema for exactly horizon integers."""
    return {
        "type": "object",
        "properties": {"values": {"type": "array", "items": {"type": "integer"}, "minItems": horizon, "maxItems": horizon}},
        "required": ["values"],
        "additionalProperties": False,
    }


def direct_forecast(
    llm: LocalLLM, log: RunLog, history_dates: list[date], history_values: list[float], target_dates: list[date], *, step: str
) -> DirectForecast:
    """Ask the LLM to write the next len(target_dates) daily numbers itself from the last 8 weeks."""
    window = DIRECT_HISTORY_WEEKS * 7
    shown = [
        f"{day:%m-%d}({WEEKDAY_NAMES[day.weekday()]}) {value:g}"
        for day, value in zip(history_dates[-window:], history_values[-window:])
    ]
    target_text = ", ".join(f"{day:%m-%d}({WEEKDAY_NAMES[day.weekday()]})" for day in target_dates)
    user_prompt = (
        f"최근 {len(shown)}일의 하루 값입니다.\n" + "\n".join(shown) + "\n\n"
        f"다음 {len(target_dates)}일의 하루 값을 직접 예측해 정수 {len(target_dates)}개로 쓰세요. 순서: {target_text}"
    )
    result = ask_json(
        llm,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
        schema=direct_schema(len(target_dates)),
        log=log,
        step=step,
        max_attempts=2,
        max_tokens=len(target_dates) * 8 + 40,
    )
    values = result.data.get("values") if result.ok and isinstance(result.data, dict) else None
    if not isinstance(values, list) or len(values) != len(target_dates):
        return DirectForecast(values=None, ok=False, attempts=result.attempts, issues=result.issues or ["숫자 개수가 맞지 않습니다."])
    return DirectForecast(values=[max(0.0, float(value)) for value in values], ok=True, attempts=result.attempts)
