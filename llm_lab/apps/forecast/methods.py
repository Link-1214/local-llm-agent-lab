"""
Local LLM Lab - Forecast Methods

역할:
- 예측 앱이 고를 수 있는 고정 메뉴의 방법 5개를 표준 라이브러리만으로 구현한다(D-006, D-008).
  naive, seasonal_naive(7), moving_average(k), weekday_profile_with_trend(weeks, trend), holt_winters(alpha, beta, gamma)
- LLM이 쓴 방법 이름과 설정값을 검사해 고칠 곳을 한국어 문장으로 돌려준다(D-004).

중요 정책:
- 모든 방법은 "하루 값 목록 → 다음 horizon일 값 목록"인 순수 함수다. 날짜는 몰라도 된다.
  요일 위치는 목록 안의 순서(index % 7)로 맞춘다. 목록은 빠진 날 없이 하루 간격이어야 한다.
- 행 수 예측이므로 음수 예측은 0으로 자른다.
- 설정값의 안전 범위는 PARAM_RULES 한 곳에 둔다. 프롬프트의 메뉴 설명도 여기서 만든다.

주의:
- 방법을 추가하면 PARAM_RULES, MIN_HISTORY 계산, forecast_values 분기, tests/test_forecast.py를 함께 고친다.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any

from llm_lab.errors import LabError

SEASON_LENGTH = 7


class ForecastError(LabError):
    """Raised when a forecast cannot be produced from the given series or settings."""

    default_message = "예측을 만들 수 없습니다."


@dataclass(frozen=True)
class ParamRule:
    """Allowed type and range of one method setting."""

    name: str
    kind: str
    low: float = 0.0
    high: float = 0.0
    meaning: str = ""


PARAM_RULES: dict[str, tuple[ParamRule, ...]] = {
    "naive": (),
    "seasonal_naive": (),
    "moving_average": (ParamRule("k", "int", 2, 28, "최근 며칠 평균"),),
    "weekday_profile_with_trend": (
        ParamRule("weeks", "int", 2, 8, "최근 몇 주의 요일별 평균"),
        ParamRule("trend", "bool", meaning="직선 추세를 곱할지"),
    ),
    "holt_winters": (
        ParamRule("alpha", "float", 0.05, 0.9, "수준 반영 속도"),
        ParamRule("beta", "float", 0.0, 0.3, "추세 반영 속도"),
        ParamRule("gamma", "float", 0.05, 0.9, "요일 패턴 반영 속도"),
    ),
}
METHOD_NAMES = tuple(PARAM_RULES)
METHOD_DESCRIPTIONS = {
    "naive": "마지막 날 값을 그대로 반복",
    "seasonal_naive": "7일 전 같은 요일 값을 반복",
    "moving_average": "최근 k일 평균을 반복",
    "weekday_profile_with_trend": "최근 weeks주의 요일별 평균(× 직선 추세)",
    "holt_winters": "가법 Holt-Winters, 주간(7일) 계절",
}


def method_menu_text() -> str:
    """Return the Korean method menu shown to the LLM, generated from PARAM_RULES."""
    lines = []
    for method_name in METHOD_NAMES:
        rules = PARAM_RULES[method_name]
        if rules:
            settings = ", ".join(_rule_text(rule) for rule in rules)
        else:
            settings = "설정 없음(params는 {})"
        lines.append(f"- {method_name}: {METHOD_DESCRIPTIONS[method_name]}. 설정: {settings}")
    return "\n".join(lines)


def min_history(method_name: str, params: dict[str, Any]) -> int:
    """Return how many daily values the method needs before it can forecast."""
    if method_name == "naive":
        return 1
    if method_name == "seasonal_naive":
        return SEASON_LENGTH
    if method_name == "moving_average":
        return int(params.get("k") or 2)
    if method_name == "weekday_profile_with_trend":
        return SEASON_LENGTH * int(params.get("weeks") or 2)
    return SEASON_LENGTH * 2


def validate_params(method_name: Any, params: Any, *, history_length: int) -> list[str]:
    """Return Korean issues for one method choice; an empty list means it can run."""
    if method_name not in PARAM_RULES:
        return [f"방법 '{method_name}'은 메뉴에 없습니다. 고를 수 있는 방법: {', '.join(METHOD_NAMES)}"]
    if not isinstance(params, dict):
        return [f"{method_name}의 params는 JSON 객체여야 합니다."]
    issues = []
    rules = PARAM_RULES[method_name]
    allowed_names = {rule.name for rule in rules}
    for extra_name in sorted(set(params) - allowed_names):
        issues.append(f"{method_name}에는 '{extra_name}' 설정이 없습니다. 지우세요.")
    for rule in rules:
        if rule.name not in params or params[rule.name] is None:
            issues.append(f"{method_name}에는 {_rule_text(rule)} 설정이 필요합니다.")
            continue
        issue = _value_issue(method_name, rule, params[rule.name])
        if issue:
            issues.append(issue)
    if not issues:
        needed = min_history(method_name, params)
        if needed > history_length:
            issues.append(f"{method_name}{_params_text(params)}은 {needed}일이 필요한데 맞춤에 쓸 날이 {history_length}일뿐입니다. 설정을 줄이세요.")
    return issues


def forecast_values(method_name: str, params: dict[str, Any], history: list[float], horizon: int) -> list[float]:
    """Return horizon forecasts from a daily history using one menu method, or raise ForecastError."""
    issues = validate_params(method_name, params, history_length=len(history))
    if issues:
        raise ForecastError("예측 방법 설정을 확인해 주세요.", detail="; ".join(issues))
    if horizon < 1:
        raise ForecastError("예측 기간은 1일 이상이어야 합니다.", detail=f"horizon={horizon}")
    if method_name == "naive":
        raw = [history[-1]] * horizon
    elif method_name == "seasonal_naive":
        raw = seasonal_naive(history, horizon)
    elif method_name == "moving_average":
        raw = moving_average(history, horizon, window_days=int(params["k"]))
    elif method_name == "weekday_profile_with_trend":
        raw = weekday_profile_with_trend(history, horizon, weeks=int(params["weeks"]), use_trend=bool(params["trend"]))
    else:
        raw = holt_winters_additive(
            history, horizon, alpha=float(params["alpha"]), beta=float(params["beta"]), gamma=float(params["gamma"])
        )
    return [max(0.0, value) for value in raw]


def seasonal_naive(history: list[float], horizon: int) -> list[float]:
    """Repeat the last full week so each day copies the same weekday one week earlier."""
    last_week = history[-SEASON_LENGTH:]
    return [last_week[step % SEASON_LENGTH] for step in range(horizon)]


def moving_average(history: list[float], horizon: int, *, window_days: int) -> list[float]:
    """Repeat the mean of the last window_days values."""
    return [statistics.fmean(history[-window_days:])] * horizon


def weekday_profile_with_trend(history: list[float], horizon: int, *, weeks: int, use_trend: bool) -> list[float]:
    """Return weekday means of the last full weeks, optionally times a relative linear trend."""
    window_length = weeks * SEASON_LENGTH
    start_index = len(history) - window_length
    window = history[start_index:]
    position_means = [
        statistics.fmean(window[offset::SEASON_LENGTH]) for offset in range(SEASON_LENGTH)
    ]
    overall_mean = statistics.fmean(window)
    relative_slope = 0.0
    if use_trend and overall_mean > 0:
        deseasonalized = [value - (position_means[index % SEASON_LENGTH] - overall_mean) for index, value in enumerate(window)]
        relative_slope = least_squares_slope(deseasonalized) / overall_mean
    center = (window_length - 1) / 2
    forecasts = []
    for step in range(horizon):
        window_index = window_length + step
        base = position_means[window_index % SEASON_LENGTH]
        forecasts.append(base * (1 + relative_slope * (window_index - center)))
    return forecasts


def holt_winters_additive(history: list[float], horizon: int, *, alpha: float, beta: float, gamma: float) -> list[float]:
    """Return additive Holt-Winters forecasts with a 7-day season, initialised from the first two weeks."""
    period = SEASON_LENGTH
    first_week_mean = statistics.fmean(history[:period])
    second_week_mean = statistics.fmean(history[period : 2 * period])
    level = first_week_mean
    trend = (second_week_mean - first_week_mean) / period
    seasonals = [history[index] - first_week_mean for index in range(period)]
    for index in range(period, len(history)):
        seasonal = seasonals[index - period]
        previous_level = level
        level = alpha * (history[index] - seasonal) + (1 - alpha) * (level + trend)
        trend = beta * (level - previous_level) + (1 - beta) * trend
        seasonals.append(gamma * (history[index] - level) + (1 - gamma) * seasonal)
    # seasonals[i]는 history[i]와 같은 요일 위치다. 예측 step일은 마지막 주에서 같은 위치의 값을 쓴다.
    history_length = len(history)
    return [
        level + step * trend + seasonals[history_length - period + (step - 1) % period]
        for step in range(1, horizon + 1)
    ]


def least_squares_slope(values: list[float]) -> float:
    count = len(values)
    if count < 2:
        return 0.0
    mean_index = (count - 1) / 2
    mean_value = statistics.fmean(values)
    numerator = sum((index - mean_index) * (value - mean_value) for index, value in enumerate(values))
    denominator = sum((index - mean_index) ** 2 for index in range(count))
    return numerator / denominator if denominator else 0.0


def _value_issue(method_name: str, rule: ParamRule, value: Any) -> str | None:
    if rule.kind == "bool":
        return None if isinstance(value, bool) else f"{method_name}의 {rule.name}은 true 또는 false여야 합니다(지금 {value!r})."
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{method_name}의 {rule.name}은 숫자여야 합니다(지금 {value!r})."
    if rule.kind == "int" and value != int(value):
        return f"{method_name}의 {rule.name}은 정수여야 합니다(지금 {value})."
    if not rule.low <= value <= rule.high:
        return f"{method_name}의 {rule.name}은 {_range_text(rule)} 사이여야 합니다(지금 {value})."
    return None


def _rule_text(rule: ParamRule) -> str:
    if rule.kind == "bool":
        return f"{rule.name}(true/false, {rule.meaning})"
    return f"{rule.name}({_range_text(rule)}, {rule.meaning})"


def _range_text(rule: ParamRule) -> str:
    if rule.kind == "int":
        return f"{int(rule.low)}~{int(rule.high)} 정수"
    return f"{rule.low:g}~{rule.high:g}"


def _params_text(params: dict[str, Any]) -> str:
    if not params:
        return ""
    return "(" + ", ".join(f"{name}={value}" for name, value in params.items()) + ")"


def describe_method(method_name: str, params: dict[str, Any]) -> str:
    """Return a short label such as 'holt_winters(alpha=0.3, beta=0.05, gamma=0.3)'."""
    return f"{method_name}{_params_text(params)}"
