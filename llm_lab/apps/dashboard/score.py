"""
Dashboard - Scoring Against the Answer Key

역할:
- 대시보드 실행 결과(result.json)를 데이터 폴더의 정답지(answer/answer_key.json)와 대조한다(D-003, D-008).
- 이 모듈과 시험만 answer/를 읽는다. 대시보드 앱 본체는 절대 읽지 않는다.

채점 규칙:
1. 열 역할 정확도: 정답지의 모든 표·열에 대해 최종 역할(LLM 또는 기본값)이 같은 비율.
   LLM이 직접 맞힌 수(`llm_correct`, 기본값으로 메운 열은 제외)도 따로 센다.
2. 숨긴 사건 발견 — 다음 중 하나면 "드러남(revealed)":
   (가) 차트: 코드가 표시한 튀는 날 중 하나가 아래를 모두 만족
       - 같은 표(event.table)
       - 기간 겹침: 하루짜리 표시는 그 날, 7일 평균 표시는 그 구간이 사건 기간과 하루라도 겹침
       - 방향 일치: 사건 배율 > 1이면 증가, < 1(기록 누락 포함)이면 감소
       - 집계 일치: volume·drop 사건은 count·count_distinct·sum, metric 사건은 measure가 사건 열이고 mean·sum·min·max
       - 조건 일치: 사건 filter의 모든 (열, 값)이 그 차트의 filters 또는 그 계열의 group 값에 있음
         ("표.열" 형태도 열 이름 끝이 같으면 인정). filter가 비어 있으면(전체 사건) 아무 계열이나 인정.
   (나) 해설: 해설 한 줄이 사건 기간 안의 날짜(2026-08-18, 08-18, 8월 18일, 8/18 형식)를 말하고,
       사건 filter의 값을 모두 포함(filter가 비면 metric 사건은 사건 열 이름을 포함).
   - 같은 표·기간 겹침·방향 일치이지만 집계나 조건이 다르면 `date_only`(날짜만 맞음, 어디서인지는 못 짚음)로 따로 센다.
3. 사건과 무관한 표시: 어느 사건 기간과도 겹치지 않는 튀는 날 표시 수(`unrelated_flags`). 헛경보의 양을 본다.

쓰는 법: `python -m llm_lab.apps.dashboard.score <run 폴더> <데이터 폴더>` → 표준 출력 + <run 폴더>/score.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from llm_lab.core.agent import write_json
from llm_lab.errors import LabError

COUNT_AGGS = ("count", "count_distinct", "sum")
METRIC_AGGS = ("mean", "sum", "min", "max")


def score_run(run_dir: Path, dataset_dir: Path) -> dict[str, Any]:
    """Compare one dashboard run with the dataset's answer key and return the score."""
    result = _read_json(Path(run_dir) / "result.json")
    answer_key = _read_json(Path(dataset_dir) / "answer" / "answer_key.json")

    role_rows = []
    for table_name, table_info in answer_key["tables"].items():
        for column in table_info["columns"]:
            key = f"{table_name}.{column['name']}"
            predicted = result.get("roles", {}).get(key, {})
            role_rows.append(
                {
                    "column": key,
                    "truth": column["role"],
                    "predicted": predicted.get("role"),
                    "source": predicted.get("source"),
                    "correct": predicted.get("role") == column["role"],
                }
            )
    correct = sum(1 for row in role_rows if row["correct"])
    llm_correct = sum(1 for row in role_rows if row["correct"] and row["source"] == "llm")

    anomalies = result.get("anomalies", [])
    summary_lines = result.get("summary", [])
    event_rows = [_score_event(event, anomalies, summary_lines) for event in answer_key.get("events", [])]
    windows = [(_as_date(event["start"]), _as_date(event["end"])) for event in answer_key.get("events", [])]
    unrelated = [
        record
        for record in anomalies
        if not any(_overlaps(_as_date(record["start"]), _as_date(record["end"]), start, end) for start, end in windows)
    ]
    return {
        "run_dir": str(run_dir),
        "dataset": answer_key.get("name"),
        "model": result.get("model"),
        "role_accuracy": round(correct / max(1, len(role_rows)), 3),
        "role_correct": correct,
        "role_llm_correct": llm_correct,
        "role_total": len(role_rows),
        "role_mistakes": [row for row in role_rows if not row["correct"]],
        "events": event_rows,
        "events_revealed": sum(1 for row in event_rows if row["revealed"]),
        "events_date_only": sum(1 for row in event_rows if not row["revealed"] and row["date_only"]),
        "events_total": len(event_rows),
        "flags_total": len(anomalies),
        "unrelated_flags": len(unrelated),
        "llm_calls": result.get("timings", {}).get("llm_calls"),
        "total_seconds": result.get("timings", {}).get("total_seconds"),
        "fallbacks": result.get("fallbacks", []),
    }


def _score_event(event: dict[str, Any], anomalies: list[dict[str, Any]], summary_lines: list[str]) -> dict[str, Any]:
    start, end = _as_date(event["start"]), _as_date(event["end"])
    ratio = event.get("measured_ratio", event.get("expected_ratio", 1.0))
    direction = "up" if ratio is not None and ratio > 1 else "down"
    chart_hits = []
    date_hits = []
    for record in anomalies:
        if record.get("table") != event["table"] or record.get("direction") != direction:
            continue
        if not _overlaps(_as_date(record["start"]), _as_date(record["end"]), start, end):
            continue
        date_hits.append(record)
        if _aggregation_matches(record, event) and _conditions_match(record, event.get("filter") or {}):
            chart_hits.append(record)
    summary_hit = _summary_mentions(event, summary_lines, start, end)
    return {
        "id": event["id"],
        "title": event.get("title", ""),
        "revealed": bool(chart_hits) or summary_hit,
        "by_chart": bool(chart_hits),
        "by_summary": summary_hit,
        "date_only": bool(date_hits),
        "evidence": [
            f"{record['chart_title']} · {record['series']} · {record['date'] if record['kind'] == 'day' else record['start'] + '~' + record['end']} ({record['change_percent']:+.0f}%)"
            for record in (chart_hits or date_hits)[:3]
        ],
    }


def _aggregation_matches(record: dict[str, Any], event: dict[str, Any]) -> bool:
    if event["kind"] in ("volume", "drop"):
        return record.get("agg") in COUNT_AGGS
    measure = record.get("measure") or ""
    column = event.get("column") or ""
    same_column = measure == column or measure.endswith(f".{column}")
    return same_column and record.get("agg") in METRIC_AGGS


def _conditions_match(record: dict[str, Any], event_filter: dict[str, Any]) -> bool:
    context = {**(record.get("filters") or {}), **(record.get("group") or {})}
    for column, value in event_filter.items():
        matched = any(
            (name == column or name.endswith(f".{column}")) and str(context_value) == str(value)
            for name, context_value in context.items()
        )
        if not matched:
            return False
    return True


def _summary_mentions(event: dict[str, Any], summary_lines: list[str], start: date, end: date) -> bool:
    event_filter = event.get("filter") or {}
    needles = [str(value) for value in event_filter.values()]
    if not needles and event["kind"] == "metric" and event.get("column"):
        needles = [event["column"]]
    for line in summary_lines:
        if not any(form in line for day in _days(start, end) for form in _date_forms(day)):
            continue
        if all(needle in line for needle in needles):
            return True
    return False


def _date_forms(day: date) -> list[str]:
    return [day.isoformat(), day.isoformat()[5:], f"{day.month}월 {day.day}일", f"{day.month}/{day.day}"]


def _days(start: date, end: date) -> list[date]:
    return [start + timedelta(days=offset) for offset in range((end - start).days + 1)]


def _overlaps(first_start: date, first_end: date, second_start: date, second_end: date) -> bool:
    return first_start <= second_end and second_start <= first_end


def _as_date(text: str) -> date:
    return date.fromisoformat(str(text)[:10])


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LabError(f"채점에 필요한 파일을 읽을 수 없습니다: {path.name}", detail=str(error)) from error


def main(argv: list[str] | None = None) -> int:
    """Score one run folder and write score.json next to result.json."""
    parser = argparse.ArgumentParser(prog="python -m llm_lab.apps.dashboard.score", description="대시보드 실행을 정답지로 채점합니다.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("dataset_dir", type=Path)
    arguments = parser.parse_args(argv)
    try:
        score = score_run(arguments.run_dir, arguments.dataset_dir)
    except LabError as error:
        print(f"오류: {error.user_message}", file=sys.stderr)
        return 2
    write_json(arguments.run_dir / "score.json", score)
    print(f"열 역할 {score['role_correct']}/{score['role_total']} (LLM이 직접 맞힘 {score['role_llm_correct']})")
    for row in score["events"]:
        mark = "드러남" if row["revealed"] else ("날짜만" if row["date_only"] else "못 찾음")
        print(f"- {row['id']} {row['title']}: {mark} {'; '.join(row['evidence'])}")
    print(f"숨긴 사건 {score['events_revealed']}/{score['events_total']}, 사건과 무관한 표시 {score['unrelated_flags']}/{score['flags_total']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
