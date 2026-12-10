"""
Local LLM Lab - Forecast Daily Series

역할:
- 고른 표·날짜 열로 하루 행 수(또는 수치 열 합계) 시계열을 만든다.
- LLM에게 줄 짧은 숫자 요약을 만든다: 요일별 평균, 최근 추세, 같은 요일 중앙값과 크게 다른 날.
- 예측 오차(MAPE, MAE)를 계산한다.

중요 정책:
- 시계열은 첫날부터 마지막 날까지 빠진 날 없이 채운다. 기록이 없는 날은 0이다.
- "이상한 날"은 앞뒤 4주의 같은 요일 값 중앙값과 30% 이상 차이 나는 날이다.
  맞춤에서 뺄 때는 날을 지우지 않고 그 중앙값으로 바꿔 넣는다(요일 위치가 밀리지 않게).
- MAPE는 실제값이 0인 날을 빼고 계산한다. 그런 날만 있으면 None이다.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from datetime import date, timedelta

from llm_lab.apps.forecast.methods import SEASON_LENGTH, ForecastError, least_squares_slope
from llm_lab.core.table import Table, parse_date

WEEKDAY_NAMES = ("월", "화", "수", "목", "금", "토", "일")
ANOMALY_THRESHOLD = 0.3
ANOMALY_NEIGHBOR_WEEKS = 4
SUMMARY_WEEKS = 8
MAX_ANOMALIES_IN_PROMPT = 8


@dataclass(frozen=True)
class DailySeries:
    """Gap-free daily values of one table, counted or summed by a date column."""

    table: str
    date_column: str
    measure: str | None
    dates: list[date]
    values: list[float]
    unparsed_rows: int = 0


@dataclass(frozen=True)
class Anomaly:
    """One day far from the median of the same weekday in nearby weeks."""

    index: int
    day: date
    value: float
    expected: float

    @property
    def change_percent(self) -> float:
        """Return the percent difference from the expected value."""
        return round(100 * (self.value / self.expected - 1), 1) if self.expected else 0.0


@dataclass(frozen=True)
class SeriesSummary:
    """Compact numbers about a series that the LLM uses to judge its character."""

    first_day: date
    last_day: date
    day_count: int
    weekday_means: list[float]
    overall_mean: float
    weekday_spread: float
    recent_change_percent: float
    slope_percent_per_week: float
    anomalies: list[Anomaly] = field(default_factory=list)


def build_daily_series(table: Table, date_column: str, measure: str | None = None) -> DailySeries:
    """Count rows (or sum measure) per day and fill missing days with 0, or raise ForecastError."""
    totals: dict[date, float] = {}
    unparsed_rows = 0
    for row in table.rows:
        day = parse_date(row.get(date_column))
        if day is None:
            unparsed_rows += 1
            continue
        if measure is None:
            amount = 1.0
        else:
            raw = row.get(measure)
            amount = float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else 0.0
        totals[day] = totals.get(day, 0.0) + amount
    if not totals:
        raise ForecastError(f"'{table.name}.{date_column}'에서 날짜를 하나도 읽지 못했습니다.")
    first_day, last_day = min(totals), max(totals)
    dates = [first_day + timedelta(days=offset) for offset in range((last_day - first_day).days + 1)]
    return DailySeries(
        table=table.name,
        date_column=date_column,
        measure=measure,
        dates=dates,
        values=[totals.get(day, 0.0) for day in dates],
        unparsed_rows=unparsed_rows,
    )


def find_anomalies(values: list[float], dates: list[date] | None = None, *, threshold: float = ANOMALY_THRESHOLD) -> list[Anomaly]:
    """Return days whose value differs from the same-weekday neighbour median by more than threshold."""
    anomalies = []
    for index, value in enumerate(values):
        expected = _same_weekday_median(values, index)
        if expected is None or expected <= 0:
            continue
        if abs(value / expected - 1) > threshold:
            day = dates[index] if dates else date.min
            anomalies.append(Anomaly(index=index, day=day, value=value, expected=expected))
    return anomalies


def clean_anomalies(values: list[float], anomalies: list[Anomaly]) -> list[float]:
    """Return a copy of values with each anomalous day replaced by its same-weekday median."""
    cleaned = list(values)
    for anomaly in anomalies:
        cleaned[anomaly.index] = anomaly.expected
    return cleaned


def summarize_series(series: DailySeries, anomalies: list[Anomaly]) -> SeriesSummary:
    """Return weekday means, recent change and trend slope over the last SUMMARY_WEEKS weeks."""
    window_length = min(len(series.values), SUMMARY_WEEKS * SEASON_LENGTH)
    window_values = series.values[-window_length:]
    window_dates = series.dates[-window_length:]
    weekday_buckets: list[list[float]] = [[] for _ in range(SEASON_LENGTH)]
    for day, value in zip(window_dates, window_values):
        weekday_buckets[day.weekday()].append(value)
    weekday_means = [round(statistics.fmean(bucket), 1) if bucket else 0.0 for bucket in weekday_buckets]
    overall_mean = statistics.fmean(window_values)
    positive_means = [mean for mean in weekday_means if mean > 0]
    weekday_spread = round(max(positive_means) / min(positive_means), 2) if positive_means else 1.0

    half = min(4 * SEASON_LENGTH, len(series.values) // 2)
    recent_mean = statistics.fmean(series.values[-half:])
    previous_mean = statistics.fmean(series.values[-2 * half : -half])
    recent_change_percent = round(100 * (recent_mean / previous_mean - 1), 1) if previous_mean else 0.0

    weekly_totals = [sum(window_values[start : start + SEASON_LENGTH]) for start in range(window_length % SEASON_LENGTH, window_length, SEASON_LENGTH)]
    slope_percent_per_week = 0.0
    if len(weekly_totals) >= 2 and statistics.fmean(weekly_totals) > 0:
        slope_percent_per_week = round(100 * least_squares_slope(weekly_totals) / statistics.fmean(weekly_totals), 1)
    return SeriesSummary(
        first_day=series.dates[0],
        last_day=series.dates[-1],
        day_count=len(series.values),
        weekday_means=weekday_means,
        overall_mean=round(overall_mean, 1),
        weekday_spread=weekday_spread,
        recent_change_percent=recent_change_percent,
        slope_percent_per_week=slope_percent_per_week,
        anomalies=anomalies,
    )


def summary_text(series: DailySeries, summary: SeriesSummary) -> str:
    """Return the short Korean numeric summary given to the LLM."""
    target = f"'{series.measure}' 합계" if series.measure else "행 수"
    weekday_text = ", ".join(f"{name} {mean:g}" for name, mean in zip(WEEKDAY_NAMES, summary.weekday_means))
    lines = [
        f"대상: 표 {series.table}의 하루 {target} ({summary.first_day} ~ {summary.last_day}, {summary.day_count}일)",
        f"최근 {SUMMARY_WEEKS}주 요일별 평균: {weekday_text} (전체 평균 {summary.overall_mean:g})",
        f"요일 차이: 가장 많은 요일이 가장 적은 요일의 {summary.weekday_spread:g}배",
        f"최근 4주 평균은 그 전 4주보다 {summary.recent_change_percent:+g}%",
        f"최근 {SUMMARY_WEEKS}주 주간 합계의 직선 기울기: 주당 {summary.slope_percent_per_week:+g}%",
    ]
    if summary.anomalies:
        shown = summary.anomalies[:MAX_ANOMALIES_IN_PROMPT]
        anomaly_text = "; ".join(
            f"{anomaly.day}({WEEKDAY_NAMES[anomaly.day.weekday()]}) {anomaly.value:g} (보통 {anomaly.expected:g}, {anomaly.change_percent:+g}%)"
            for anomaly in shown
        )
        more = f" 외 {len(summary.anomalies) - len(shown)}일" if len(summary.anomalies) > len(shown) else ""
        lines.append(f"이상한 날 {len(summary.anomalies)}일(같은 요일 중앙값과 30% 넘게 차이): {anomaly_text}{more}")
    else:
        lines.append("이상한 날: 없음(같은 요일 중앙값과 30% 넘게 차이 나는 날 없음)")
    return "\n".join(lines)


def mape_percent(actual: list[float], predicted: list[float]) -> float | None:
    """Return mean absolute percentage error over days with non-zero actuals, or None."""
    pairs = [(real, guess) for real, guess in zip(actual, predicted) if real]
    if not pairs:
        return None
    return round(100 * statistics.fmean(abs(real - guess) / abs(real) for real, guess in pairs), 2)


def mae(actual: list[float], predicted: list[float]) -> float:
    """Return mean absolute error over paired days."""
    pairs = list(zip(actual, predicted))
    if not pairs:
        raise ForecastError("오차를 계산할 날이 없습니다.")
    return round(statistics.fmean(abs(real - guess) for real, guess in pairs), 2)


def _same_weekday_median(values: list[float], index: int) -> float | None:
    neighbours = []
    for week_offset in range(1, ANOMALY_NEIGHBOR_WEEKS + 1):
        for neighbour_index in (index - week_offset * SEASON_LENGTH, index + week_offset * SEASON_LENGTH):
            if 0 <= neighbour_index < len(values):
                neighbours.append(values[neighbour_index])
    if len(neighbours) < 2:
        return None
    return statistics.median(neighbours)

