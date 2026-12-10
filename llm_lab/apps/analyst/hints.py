"""
Local LLM Lab - Analyst Hints (코드 도움)

역할:
- 집계 결과에서 "평소와 다른 구간"을 코드가 찾아 짧은 힌트 문장으로 돌려준다.
- 작은 모델은 126행짜리 일별 표를 받아도 어디가 튀었는지 스스로 못 찾는다. 이 힌트가
  "작동한다"와 "헤맨다"를 가르는 가장 큰 장치다(도움 수준은 runner.HELP_LEVELS 참고).

중요 정책:
- 일별(day): 같은 계열의 같은 요일 중앙값을 평소값으로 본다(요일 주기 제거).
- 주·월별: 같은 계열 전체 중앙값을 평소값으로 본다. 건수·합계는 그 기간에 실제로 데이터가
  있는 날 수로 나눠 하루 평균으로 비교한다(첫 주·마지막 주가 잘려 보이는 착시 방지).
- 건수·합계에서 결과에 없는 기간은 0으로 채운다. 기록 누락(drop)은 "행이 없는 날"로만 보인다.
- 잡음 크기는 잔차의 MAD(중앙 절대 편차)로 재고, 건수는 sqrt(평소값)을 바닥으로 둔다.
- 연속된 같은 방향 구간은 하나로 묶고, 묶음 점수는 z의 합/sqrt(길이)로 매긴다.
- 건수 평소값이 하루 3건 미만인 칸은 보지 않는다. hard_orders 4B 실행에서 "지점×상품 0.5건 → 5건, 10배" 같은
  잡음 힌트를 모델이 그대로 사건으로 받아 적은 일(헛발견 4개)을 막으려는 것이다.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from llm_lab.core.table import Table, date_column_candidates, parse_date

ADDITIVE_AGGS = ("count", "sum", "count_distinct")
POINT_Z = 2.0
RUN_Z = 3.5
MIN_EFFECT = 0.25
MIN_SERIES_POINTS = 4
MIN_COUNT_BASELINE = 3.0
GRAIN_UNITS = {"day": "일", "week": "주", "month": "개월"}


@dataclass(frozen=True)
class DateSpan:
    """First and last date found in one date column of one table."""

    table: str
    column: str
    first: date
    last: date

    @property
    def days(self) -> int:
        """Return the number of calendar days covered."""
        return (self.last - self.first).days + 1


@dataclass(frozen=True)
class Deviation:
    """One run of consecutive periods where a series differs from its usual level."""

    group: tuple[tuple[str, str], ...]
    start: str
    end: str
    periods: int
    grain: str
    value: float
    baseline: float
    ratio: float
    score: float
    per_day: bool = False

    @property
    def direction(self) -> str:
        """Return "up" or "down"."""
        return "up" if self.ratio >= 1 else "down"

    def label(self) -> str:
        """Return the group as "col=value, ..." or "전체"."""
        return ", ".join(f"{column}={value}" for column, value in self.group) or "전체"


@dataclass(frozen=True)
class GroupShift:
    """One group whose value differs from a reference (whole period or the other groups)."""

    group: tuple[tuple[str, str], ...]
    value: float
    reference: float
    ratio: float
    reference_kind: str
    share_now: float | None = None
    share_before: float | None = None


def find_date_spans(tables: dict[str, Table]) -> dict[tuple[str, str], DateSpan]:
    """Return the date range of every date-like column, keyed by (table, column)."""
    spans: dict[tuple[str, str], DateSpan] = {}
    for table in tables.values():
        for column_name in date_column_candidates(table):
            days = [parse_date(row[column_name]) for row in table.rows]
            filled = [day for day in days if day is not None]
            if filled:
                spans[(table.name, column_name)] = DateSpan(table.name, column_name, min(filled), max(filled))
    return spans


def period_key(day: date, grain: str) -> str:
    """Return the bucket label core.aggregate uses for a day at a grain."""
    if grain == "week":
        return (day - timedelta(days=day.weekday())).isoformat()
    if grain == "month":
        return day.strftime("%Y-%m")
    return day.isoformat()


def period_layout(first: date, last: date, grain: str) -> tuple[list[str], dict[str, int]]:
    """Return ordered period labels between two dates and how many data days each covers."""
    labels: list[str] = []
    covered: dict[str, int] = {}
    day = first
    while day <= last:
        label = period_key(day, grain)
        if label not in covered:
            labels.append(label)
            covered[label] = 0
        covered[label] += 1
        day += timedelta(days=1)
    return labels, covered


def series_deviations(
    query: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    span: DateSpan | None,
    top: int = 3,
) -> list[Deviation]:
    """Return the strongest unusual runs in a time-bucketed result, strongest first."""
    time_spec = query.get("time") or None
    if not time_spec or not rows:
        return []
    grain = time_spec.get("grain", "day")
    group_by = list(query.get("group_by") or [])
    additive = query.get("agg") in ADDITIVE_AGGS
    first, last = _window_bounds(query, rows, span)
    if first is None or last is None:
        return []
    labels, covered = period_layout(first, last, grain)

    series: dict[tuple[tuple[str, str], ...], dict[str, float]] = {}
    for row in rows:
        group = tuple((name, _text(row.get(name))) for name in group_by)
        series.setdefault(group, {})[str(row["period"])] = float(row["value"])

    deviations: list[Deviation] = []
    for group, by_period in series.items():
        values: list[float | None] = []
        for label in labels:
            raw = by_period.get(label)
            if raw is None:
                raw = 0.0 if additive else None
            if raw is not None and additive and grain != "day":
                raw = raw / max(1, covered[label])
            values.append(raw)
        deviations.extend(_series_runs(
            group, labels, values, grain=grain, count_like=query.get("agg") in ("count", "count_distinct"), covered=covered,
            per_day=additive and grain != "day",
        ))
    deviations.sort(key=lambda deviation: abs(deviation.score), reverse=True)
    return deviations[:top]


def group_shifts(
    query: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    reference_rows: list[dict[str, Any]] | None,
    window_days: int,
    total_days: int,
    top: int = 3,
) -> list[GroupShift]:
    """Compare groups of a no-time result to the whole period (when dated) or to each other."""
    group_by = list(query.get("group_by") or [])
    if not group_by or not rows:
        return []
    additive = query.get("agg") in ADDITIVE_AGGS
    current = {tuple((name, _text(row.get(name))) for name in group_by): float(row["value"]) for row in rows}
    shifts: list[GroupShift] = []
    if reference_rows is not None:
        reference = {tuple((name, _text(row.get(name))) for name in group_by): float(row["value"]) for row in reference_rows}
        now_total = sum(current.values()) or 1.0
        before_total = sum(reference.values()) or 1.0
        for group, reference_value in reference.items():
            value = current.get(group, 0.0 if additive else None)
            if value is None:
                continue
            if additive:
                per_day_now = value / max(1, window_days)
                per_day_reference = reference_value / max(1, total_days)
            else:
                per_day_now, per_day_reference = value, reference_value
            if per_day_reference <= 0:
                continue
            ratio = per_day_now / per_day_reference
            is_count = query.get("agg") == "count"
            shifts.append(GroupShift(
                group=group,
                value=per_day_now,
                reference=per_day_reference,
                ratio=ratio,
                reference_kind="전체 기간",
                share_now=round(100 * value / now_total, 1) if is_count else None,
                share_before=round(100 * reference_value / before_total, 1) if is_count else None,
            ))
    else:
        middle = statistics.median(current.values())
        if middle <= 0:
            return []
        for group, value in current.items():
            shifts.append(GroupShift(group=group, value=value, reference=middle, ratio=value / middle, reference_kind="그룹 중앙값"))
    shifts = [shift for shift in shifts if abs(shift.ratio - 1) >= MIN_EFFECT]
    shifts.sort(key=lambda shift: abs(math.log(max(shift.ratio, 1e-3))), reverse=True)
    return shifts[:top]


def describe_deviation(deviation: Deviation) -> str:
    """Return one Korean hint line for a deviation."""
    unit = GRAIN_UNITS.get(deviation.grain, "")
    period = deviation.start if deviation.start == deviation.end else f"{deviation.start}~{deviation.end}"
    per_day = " (하루 평균)" if deviation.per_day else ""
    word = "증가" if deviation.direction == "up" else "감소"
    return (
        f"- {deviation.label()}: {period} ({deviation.periods}{unit}) 평소 {deviation.baseline:.1f} → "
        f"{deviation.value:.1f}{per_day}, {deviation.ratio:.2f}배 {word}"
    )


def describe_shift(shift: GroupShift) -> str:
    """Return one Korean hint line for a group shift."""
    label = ", ".join(f"{column}={value}" for column, value in shift.group)
    share = ""
    if shift.share_now is not None and shift.share_before is not None:
        share = f", 비중 {shift.share_before}% → {shift.share_now}%"
    return f"- {label}: {shift.reference_kind} {shift.reference:.1f} → {shift.value:.1f}, {shift.ratio:.2f}배{share}"


def _window_bounds(query: dict[str, Any], rows: list[dict[str, Any]], span: DateSpan | None) -> tuple[date | None, date | None]:
    if span is not None:
        first, last = span.first, span.last
    else:
        days = [parse_date(str(row["period"])) for row in rows]
        filled = [day for day in days if day is not None]
        if not filled:
            return None, None
        first, last = min(filled), max(filled)
    date_from = parse_date(query["date_from"]) if query.get("date_from") else None
    date_to = parse_date(query["date_to"]) if query.get("date_to") else None
    if date_from and date_from > first:
        first = date_from
    if date_to and date_to < last:
        last = date_to
    return first, last


def _series_runs(
    group: tuple[tuple[str, str], ...],
    labels: list[str],
    values: list[float | None],
    *,
    grain: str,
    count_like: bool,
    covered: dict[str, int],
    per_day: bool,
) -> list[Deviation]:
    filled = [value for value in values if value is not None]
    if len(filled) < MIN_SERIES_POINTS:
        return []
    baselines = _baselines(labels, values, grain=grain)
    residuals = [value - baseline for value, baseline in zip(values, baselines) if value is not None and baseline is not None]
    mad_scale = 1.4826 * statistics.median(abs(residual) for residual in residuals) if residuals else 0.0

    flags: list[float | None] = []
    for label, value, baseline in zip(labels, values, baselines):
        if value is None or baseline is None or baseline <= 0 or (count_like and baseline < MIN_COUNT_BASELINE):
            flags.append(None)
            continue
        floor = math.sqrt(baseline / max(1, covered[label])) if count_like else 0.02 * baseline
        scale = max(mad_scale, floor, 1e-9)
        z_score = (value - baseline) / scale
        if abs(z_score) >= POINT_Z and abs(value / baseline - 1) >= MIN_EFFECT:
            flags.append(z_score)
        else:
            flags.append(None)

    runs: list[Deviation] = []
    index = 0
    while index < len(labels):
        if flags[index] is None:
            index += 1
            continue
        sign = flags[index] > 0
        end = index
        while end + 1 < len(labels) and flags[end + 1] is not None and (flags[end + 1] > 0) == sign:
            end += 1
        z_scores = [flags[position] for position in range(index, end + 1)]
        combined = sum(z_scores) / math.sqrt(len(z_scores))
        if abs(combined) >= RUN_Z:
            run_values = [values[position] or 0.0 for position in range(index, end + 1)]
            run_baselines = [baselines[position] or 0.0 for position in range(index, end + 1)]
            value_mean = sum(run_values) / len(run_values)
            baseline_mean = sum(run_baselines) / len(run_baselines)
            runs.append(Deviation(
                group=group,
                start=_period_start(labels[index], grain),
                end=_period_end(labels[end], grain),
                periods=end - index + 1,
                grain=grain,
                value=round(value_mean, 2),
                baseline=round(baseline_mean, 2),
                ratio=round(value_mean / baseline_mean, 2) if baseline_mean else 0.0,
                score=round(combined, 2),
                per_day=per_day,
            ))
        index = end + 1
    return runs


def _baselines(labels: list[str], values: list[float | None], *, grain: str) -> list[float | None]:
    if grain != "day":
        filled = [value for value in values if value is not None]
        middle = statistics.median(filled) if filled else None
        return [middle for _ in labels]
    by_weekday: dict[int, list[float]] = {}
    weekdays = []
    for label, value in zip(labels, values):
        weekday = date.fromisoformat(label).weekday()
        weekdays.append(weekday)
        if value is not None:
            by_weekday.setdefault(weekday, []).append(value)
    medians = {weekday: statistics.median(items) for weekday, items in by_weekday.items() if len(items) >= 2}
    return [medians.get(weekday) for weekday in weekdays]


def _period_start(label: str, grain: str) -> str:
    if grain == "month":
        return f"{label}-01"
    return label


def _period_end(label: str, grain: str) -> str:
    if grain == "week":
        return (date.fromisoformat(label) + timedelta(days=6)).isoformat()
    if grain == "month":
        year, month = (int(part) for part in label.split("-"))
        next_month = date(year + (month == 12), month % 12 + 1, 1)
        return (next_month - timedelta(days=1)).isoformat()
    return label


def _text(value: Any) -> str:
    return "" if value is None else str(value)
