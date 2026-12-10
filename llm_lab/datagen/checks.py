"""
Local LLM Lab - Planted Event Checks

역할:
- 만들어진 데이터에서 숨긴 사건의 효과를 다시 재서 정답지에 적는다.
- "설계도에 적었다"가 아니라 "데이터에서 실제로 보인다"를 보장한다(킥오프 1단계 완료 기준).

측정 방식:
- volume·drop: 사건 기간의 해당 조건 건수 ÷ 같은 요일 기준 건수.
  기준은 사건 기간 밖, 앞뒤 28일 안의 같은 요일 건수의 중앙값이다(추세 영향을 줄이려고).
- metric: 사건 기간의 해당 조건 평균값 ÷ 기간 밖 앞뒤 28일의 같은 조건 평균값.
- 기대 효과의 절반 이상이 보이면 "찾을 수 있음"으로 본다.
"""

from __future__ import annotations

import statistics
from collections import Counter
from datetime import date
from typing import Any

from llm_lab.datagen.generator import INTERNAL_TIMESTAMP_KEY, GeneratedDataset, event_dates, row_matches

BASELINE_WINDOW_DAYS = 28


def measure_events(dataset: GeneratedDataset) -> list[dict[str, Any]]:
    """Return one measurement record per planted event, in blueprint order."""
    blueprint = dataset.blueprint
    windows_by_table: dict[str, set[date]] = {}
    for event in blueprint["events"]:
        windows_by_table.setdefault(event["table"], set()).update(event_dates(event))

    measurements = []
    for event in blueprint["events"]:
        rows = dataset.tables[event["table"]].rows
        window = set(event_dates(event))
        excluded = windows_by_table[event["table"]]
        if event["kind"] == "metric":
            measured_ratio = _metric_ratio(rows, event, window, excluded)
            expected_ratio = event["factor"]
        else:
            measured_ratio = _count_ratio(rows, event, window, excluded)
            expected_ratio = event["factor"] if event["kind"] == "volume" else 1 - event["percent"] / 100
        measurements.append(
            {
                "id": event["id"],
                "title": event["title"],
                "kind": event["kind"],
                "table": event["table"],
                "start": event["start"],
                "end": max(window).isoformat(),
                "filter": event["filter"],
                "column": event.get("column"),
                "expected_ratio": round(expected_ratio, 3),
                "measured_ratio": None if measured_ratio is None else round(measured_ratio, 3),
                "detectable": _is_detectable(expected_ratio, measured_ratio),
            }
        )
    return measurements


def _count_ratio(
    rows: list[dict[str, Any]], event: dict[str, Any], window: set[date], excluded: set[date]
) -> float | None:
    counts = Counter(row[INTERNAL_TIMESTAMP_KEY].date() for row in rows if row_matches(row, event["filter"]))
    all_dates = sorted({row[INTERNAL_TIMESTAMP_KEY].date() for row in rows} | window)
    window_total = 0
    baseline_total = 0.0
    for day in sorted(window):
        neighbors = [
            counts.get(other_day, 0)
            for other_day in all_dates
            if other_day.weekday() == day.weekday()
            and other_day not in excluded
            and abs((other_day - day).days) <= BASELINE_WINDOW_DAYS
        ]
        if not neighbors:
            return None
        window_total += counts.get(day, 0)
        baseline_total += statistics.median(neighbors)
    return window_total / baseline_total if baseline_total else None


def _metric_ratio(
    rows: list[dict[str, Any]], event: dict[str, Any], window: set[date], excluded: set[date]
) -> float | None:
    first_day = min(window)
    last_day = max(window)
    inside: list[float] = []
    outside: list[float] = []
    for row in rows:
        value = row.get(event["column"])
        if value is None or not row_matches(row, event["filter"]):
            continue
        day = row[INTERNAL_TIMESTAMP_KEY].date()
        if day in window:
            inside.append(value)
        elif day not in excluded and (
            0 < (first_day - day).days <= BASELINE_WINDOW_DAYS or 0 < (day - last_day).days <= BASELINE_WINDOW_DAYS
        ):
            outside.append(value)
    if not inside or not outside or statistics.fmean(outside) == 0:
        return None
    return statistics.fmean(inside) / statistics.fmean(outside)


def _is_detectable(expected_ratio: float, measured_ratio: float | None) -> bool:
    if measured_ratio is None:
        return False
    if expected_ratio >= 1:
        return measured_ratio >= 1 + 0.5 * (expected_ratio - 1)
    return measured_ratio <= 1 - 0.5 * (1 - expected_ratio)
