"""
Local LLM Lab - Forecast Backtest

역할:
- LLM이 고른 후보 방법을 입력 데이터의 마지막 14일로 검증하고, 오차가 가장 작은 방법을 코드가 고른다(D-004, D-008).

검증 방식 (단일 분할):
- 입력의 마지막 backtest_days일을 떼어 두고, 그 앞부분만으로 맞춘 뒤 떼어 둔 날을 한 번에 예측해 비교한다.
- 여러 시점에서 반복하는 롤링 검증은 하지 않는다. 실습 데이터는 16주 안팎이라 한 번이면 충분하고 설명이 쉽다.
- exclude_anomalies이면 맞춤 구간 안에서만 이상한 날을 찾아 같은 요일 중앙값으로 바꾼다(검증 구간은 건드리지 않음).

중요 정책:
- 고르는 기준은 MAPE(낮을수록 좋음), 같으면 MAE. MAPE를 못 구하면 MAE만 본다.
- 실행에 실패한 후보는 error에 이유를 적고 선택에서 뺀다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from llm_lab.apps.forecast.methods import ForecastError, describe_method, forecast_values
from llm_lab.apps.forecast.series import clean_anomalies, find_anomalies, mae, mape_percent

BACKTEST_DAYS = 14


@dataclass(frozen=True)
class Candidate:
    """One method from the fixed menu with its settings."""

    method: str
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        """Return a readable label such as 'moving_average(k=7)'."""
        return describe_method(self.method, self.params)


@dataclass(frozen=True)
class BacktestScore:
    """Backtest forecast and errors of one candidate."""

    candidate: Candidate
    forecast: list[float]
    mape: float | None
    mae: float | None
    error: str | None = None


def fit_values(values: list[float], *, exclude_anomalies: bool) -> tuple[list[float], int]:
    """Return values to fit on (anomalies replaced when asked) and the number of replaced days."""
    if not exclude_anomalies:
        return list(values), 0
    anomalies = find_anomalies(values)
    return clean_anomalies(values, anomalies), len(anomalies)


def backtest_candidates(
    values: list[float], candidates: list[Candidate], *, exclude_anomalies: bool, backtest_days: int = BACKTEST_DAYS
) -> list[BacktestScore]:
    """Fit every candidate on all but the last backtest_days values and score it on them."""
    if len(values) <= backtest_days:
        raise ForecastError(f"검증하려면 {backtest_days}일보다 긴 기록이 필요합니다(지금 {len(values)}일).")
    training, _ = fit_values(values[:-backtest_days], exclude_anomalies=exclude_anomalies)
    actual = values[-backtest_days:]
    scores = []
    for candidate in candidates:
        try:
            forecast = forecast_values(candidate.method, candidate.params, training, backtest_days)
        except ForecastError as error:
            scores.append(BacktestScore(candidate=candidate, forecast=[], mape=None, mae=None, error=error.detail or error.user_message))
            continue
        scores.append(
            BacktestScore(candidate=candidate, forecast=forecast, mape=mape_percent(actual, forecast), mae=mae(actual, forecast))
        )
    return scores


def pick_best(scores: list[BacktestScore]) -> BacktestScore:
    """Return the runnable score with the lowest MAPE (then MAE), or raise ForecastError."""
    runnable = [score for score in scores if score.error is None and score.mae is not None]
    if not runnable:
        raise ForecastError("검증을 통과한 예측 방법이 없습니다.", detail="; ".join(str(score.error) for score in scores))
    return min(runnable, key=lambda score: (score.mape if score.mape is not None else float("inf"), score.mae))
