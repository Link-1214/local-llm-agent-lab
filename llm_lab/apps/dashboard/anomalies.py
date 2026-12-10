"""
Dashboard - Unusual Day Detection

역할:
- 대시보드의 시계열 차트마다 코드가 "일 단위" 계열을 다시 계산하고, 튀는 날을 표시한다.
  LLM은 이 판단에 끼지 않는다(D-004). 해설은 여기서 찾은 숫자만 쓴다.

판정 규칙 (단순·튼튼한 규칙):
1. 기준값: 같은 요일의 앞뒤 4주(최대 8개, 자기 자신 제외) 값의 중앙값. 요일 주기와 완만한 추세를 흡수한다.
2. 잔차: 그날 값 - 기준값.
3. 흔들림 폭: 계열 전체 잔차의 MAD(중앙 절대 편차) × 1.4826. 너무 작으면 계열 중앙값의 5%로 바닥을 둔다.
4. |잔차| ≥ 4 × 흔들림 폭 이고, 기준값 대비 변화율이 20% 이상이면 "튀는 날"로 표시한다.
- 건수·합계 계열에서 기록이 없는 날은 0으로 채운다(기록 누락이 0으로 드러나게). 평균 계열은 빈 날로 둔다.
- 같은 요일 이웃이 3개 미만인 날은 판단하지 않는다.
5. 며칠~몇 주 이어지는 작은 변화(예: 2주간 객단가 1.3배)는 하루 값으로는 흔들림에 묻힌다.
   그래서 "직전 7일 평균" 계열에도 같은 규칙을 한 번 더 적용하고, 이어진 날들을 한 구간으로 묶는다.
   구간 안에 하루짜리 튀는 날이 이미 있으면 그 날 때문에 생긴 것으로 보고 버린다.

주의:
- 2주짜리 변화도 이웃 8개 중 1개만 바뀌므로 기준값이 끌려가지 않는다.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

NEIGHBOR_WEEKS = 4
MIN_NEIGHBORS = 3
Z_THRESHOLD = 4.0
MIN_CHANGE_RATIO = 0.2
MAD_TO_SIGMA = 1.4826
SCALE_FLOOR_RATIO = 0.05
ZERO_FILL_AGGS = ("count", "sum", "count_distinct")


@dataclass(frozen=True)
class DailySeries:
    """One daily series of a chart: its group label and values on consecutive days."""

    name: str
    group: dict[str, str]
    days: list[date]
    values: list[float | None]


@dataclass(frozen=True)
class FlaggedDay:
    """One unusual day (kind "day") or stretch of days (kind "week", 7-day mean) found by the robust rule."""

    day: date
    value: float
    baseline: float
    change_percent: float
    z_score: float
    kind: str = "day"
    range_start: date | None = None
    range_end: date | None = None

    @property
    def first_day(self) -> date:
        """Return the first day covered by this flag."""
        return self.range_start or self.day

    @property
    def last_day(self) -> date:
        """Return the last day covered by this flag."""
        return self.range_end or self.day

    @property
    def direction(self) -> str:
        """Return "up" or "down"."""
        return "up" if self.value >= self.baseline else "down"


@dataclass
class SeriesFlags:
    """Flags of one series plus the series itself (for drawing markers)."""

    series: DailySeries
    flags: list[FlaggedDay] = field(default_factory=list)


def build_daily_series(
    rows: list[dict[str, Any]], *, group_column: str | None, agg: str, max_series: int = 12
) -> list[DailySeries]:
    """Turn day-grain query rows (period, value, optional group) into filled consecutive-day series."""
    by_group: dict[str, dict[date, float]] = {}
    for row in rows:
        period = row.get("period")
        if not period:
            continue
        day = date.fromisoformat(str(period)[:10])
        label = "전체" if group_column is None else _label(row.get(group_column))
        by_group.setdefault(label, {})[day] = float(row["value"])
    if not by_group:
        return []
    all_days = [day for values in by_group.values() for day in values]
    first_day, last_day = min(all_days), max(all_days)
    days = [first_day + timedelta(days=offset) for offset in range((last_day - first_day).days + 1)]
    ordered = sorted(by_group.items(), key=lambda item: sum(item[1].values()), reverse=True)[:max_series]
    fill_value = 0.0 if agg in ZERO_FILL_AGGS else None
    series_list = []
    for label, values_by_day in ordered:
        group = {} if group_column is None else {group_column: label}
        series_list.append(
            DailySeries(name=label, group=group, days=days, values=[values_by_day.get(day, fill_value) for day in days])
        )
    return series_list


def flag_unusual_days(series: DailySeries) -> list[FlaggedDay]:
    """Return days whose value is far from the same-weekday median of nearby weeks."""
    values = series.values
    baselines: list[float | None] = []
    for index, value in enumerate(values):
        if value is None:
            baselines.append(None)
            continue
        neighbors = [
            values[index + 7 * step]
            for step in [*range(-NEIGHBOR_WEEKS, 0), *range(1, NEIGHBOR_WEEKS + 1)]
            if 0 <= index + 7 * step < len(values) and values[index + 7 * step] is not None
        ]
        baselines.append(statistics.median(neighbors) if len(neighbors) >= MIN_NEIGHBORS else None)

    residuals = [
        value - baseline for value, baseline in zip(values, baselines) if value is not None and baseline is not None
    ]
    if len(residuals) < 7:
        return []
    filled = [value for value in values if value is not None]
    scale = max(
        MAD_TO_SIGMA * statistics.median(abs(residual) for residual in residuals),
        SCALE_FLOOR_RATIO * abs(statistics.median(filled)),
        1e-9,
    )
    flagged = []
    for day, value, baseline in zip(series.days, values, baselines):
        if value is None or baseline is None:
            continue
        residual = value - baseline
        change_ratio = abs(residual) / abs(baseline) if baseline else float("inf")
        z_score = residual / scale
        if abs(z_score) >= Z_THRESHOLD and change_ratio >= MIN_CHANGE_RATIO:
            change_percent = round(100 * residual / baseline, 1) if baseline else 100.0
            flagged.append(
                FlaggedDay(day=day, value=round(value, 2), baseline=round(baseline, 2), change_percent=change_percent, z_score=round(z_score, 1))
            )
    return flagged


def flag_sustained_shifts(series: DailySeries, daily_flags: list[FlaggedDay]) -> list[FlaggedDay]:
    """Return merged stretches where the trailing 7-day mean is unusual and no single day explains it."""
    rolling_values: list[float | None] = []
    for index in range(len(series.values)):
        window = [value for value in series.values[max(0, index - 6) : index + 1] if value is not None]
        rolling_values.append(statistics.fmean(window) if index >= 6 and len(window) >= 5 else None)
    rolling = DailySeries(name=series.name, group=series.group, days=series.days, values=rolling_values)
    window_flags = flag_unusual_days(rolling)
    flagged_days = {flag.day for flag in daily_flags}
    window_flags = [
        flag for flag in window_flags if not any(flag.day - timedelta(days=offset) in flagged_days for offset in range(7))
    ]
    stretches: list[list[FlaggedDay]] = []
    for flag in window_flags:
        if stretches and (flag.day - stretches[-1][-1].day).days <= 1 and flag.direction == stretches[-1][-1].direction:
            stretches[-1].append(flag)
        else:
            stretches.append([flag])
    merged = []
    for stretch in stretches:
        strongest = max(stretch, key=lambda flag: abs(flag.z_score))
        merged.append(
            FlaggedDay(
                day=strongest.day,
                value=strongest.value,
                baseline=strongest.baseline,
                change_percent=strongest.change_percent,
                z_score=strongest.z_score,
                kind="week",
                range_start=stretch[0].day - timedelta(days=6),
                range_end=stretch[-1].day,
            )
        )
    return merged


def scan_series(series_list: list[DailySeries], *, max_flags: int = 8) -> list[SeriesFlags]:
    """Flag every series (days and sustained shifts) and keep the strongest flags overall (by |z|)."""
    results = []
    for series in series_list:
        daily_flags = flag_unusual_days(series)
        results.append(SeriesFlags(series=series, flags=daily_flags + flag_sustained_shifts(series, daily_flags)))
    strongest = sorted(
        ((abs(flag.z_score), id(result), flag) for result in results for flag in result.flags), key=lambda item: item[0], reverse=True
    )[:max_flags]
    keep = {(item[1], item[2].day) for item in strongest}
    for result in results:
        result.flags = [flag for flag in result.flags if (id(result), flag.day) in keep]
    return results


def _label(value: Any) -> str:
    return "(빈 값)" if value is None else str(value)
