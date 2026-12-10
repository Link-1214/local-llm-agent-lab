"""
Local LLM Lab - Analyst Scoring (정답지 채점)

역할:
- 분석 실행 결과(result.json)를 데이터 공장의 정답지(answer/answer_key.json)와 대조한다(D-003, D-005).
- 앱 실행과 분리돼 있다. answer/를 읽는 곳은 이 모듈과 시험뿐이다.

채점 규칙 (코드 확인된 발견만 센다):
- **찾음:** 숨긴 사건마다, 아래를 모두 만족하는 확인된 발견이 하나라도 있으면 찾은 것이다.
  1. 같은 표, 기간이 사건 기간과 하루 이상 겹침
  2. 대상: 사건 filter가 있으면 발견의 column·value가 그 열·값과 같음("표.열" 앞 표 이름은 무시).
     filter가 비면(표 전체 사건) 발견도 column이 비어 있어야 함
  3. 방향: volume은 배율>1이면 up·<1이면 down, metric도 같음, drop은 down
  4. 지표: volume·drop은 metric이 count, metric 사건은 그 숫자 열
- **원인 미특정(partial):** 1·3은 맞지만 2나 4가 틀린 확인된 발견(예: 채팅 누락을 "전체 건수 감소"로만 말함).
  사건을 찾은 것으로 세지 않는다.
- **헛발견(false):** 확인됐지만 어느 사건과도 기간·방향이 겹치지 않는 발견(잡음을 사건으로 본 것).
- **확인 안 됨(unverified):** 코드 확인을 통과하지 못한 발견. 점수에 넣지 않고 따로 센다.

쓰는 법:
    python -m llm_lab.apps.analyst.score runs/<실행 폴더> data/<데이터>
    → 표준 출력에 요약, 실행 폴더에 score.json
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

from llm_lab.core.agent import write_json
from llm_lab.errors import LabError

COUNT_WORDS = ("count", "건수", "행 수", "행수", "개수")


def score_run(run_dir: Path, dataset_dir: Path) -> dict[str, Any]:
    """Return how many planted events a run found, with partial, false and unverified counts."""
    result = _read_json(run_dir / "result.json")
    answer = _read_json(dataset_dir / "answer" / "answer_key.json")
    findings = [finding for finding in result.get("findings", []) if isinstance(finding, dict)]
    verified = [finding for finding in findings if (finding.get("check") or {}).get("verified")]
    events = answer.get("events", [])

    event_rows = []
    fully_matched: set[int] = set()
    loosely_matched: set[int] = set()
    for event in events:
        matches = []
        for index, finding in enumerate(verified):
            if not _loose_match(event, finding):
                continue
            loosely_matched.add(index)
            if _target_match(event, finding) and _metric_match(event, finding):
                matches.append(index)
                fully_matched.add(index)
        event_rows.append({
            "id": event.get("id"),
            "title": event.get("title"),
            "found": bool(matches),
            "finding_numbers": [findings.index(verified[index]) + 1 for index in matches],
        })
    partial = [index for index in loosely_matched if index not in fully_matched]
    false_findings = [index for index in range(len(verified)) if index not in loosely_matched]
    return {
        "run": run_dir.name,
        "dataset": answer.get("name", dataset_dir.name),
        "model": result.get("model"),
        "help_level": result.get("help_level"),
        "events_total": len(events),
        "events_found": sum(1 for row in event_rows if row["found"]),
        "events": event_rows,
        "findings_total": len(findings),
        "verified": len(verified),
        "unverified": len(findings) - len(verified),
        "partial": len(partial),
        "false_findings": len(false_findings),
        "queries_run": result.get("queries_run"),
        "loop_attempts": result.get("loop_attempts"),
        "steps": len(result.get("steps", [])),
        "total_seconds": (result.get("summary") or {}).get("total_seconds"),
        "llm_seconds": (result.get("summary") or {}).get("llm_seconds"),
    }


def event_direction(event: dict[str, Any]) -> str:
    """Return "up" or "down" for a planted event."""
    if event.get("kind") == "drop":
        return "down"
    factor = event.get("expected_ratio") or 1.0
    return "up" if factor > 1 else "down"


def _loose_match(event: dict[str, Any], finding: dict[str, Any]) -> bool:
    if finding.get("table") != event.get("table") or finding.get("direction") != event_direction(event):
        return False
    try:
        finding_start = date.fromisoformat(str(finding.get("start_date")))
        finding_end = date.fromisoformat(str(finding.get("end_date")))
        event_start = date.fromisoformat(str(event.get("start")))
        event_end = date.fromisoformat(str(event.get("end")))
    except ValueError:
        return False
    return finding_start <= event_end and event_start <= finding_end


def _target_match(event: dict[str, Any], finding: dict[str, Any]) -> bool:
    column_name = str(finding.get("column") or "").strip()
    table_prefix = f"{event.get('table')}."
    if column_name.startswith(table_prefix):
        column_name = column_name[len(table_prefix):]
    event_filter = event.get("filter") or {}
    if not event_filter:
        return column_name == ""
    return any(column_name == name and str(finding.get("value")) == str(value) for name, value in event_filter.items())


def _metric_match(event: dict[str, Any], finding: dict[str, Any]) -> bool:
    metric = str(finding.get("metric") or "").strip()
    if event.get("kind") in ("volume", "drop"):
        return metric.lower() in COUNT_WORDS
    return metric == event.get("column")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LabError(f"채점에 필요한 파일을 읽을 수 없습니다: {path.name}", detail=str(error)) from error


def main(argv: list[str] | None = None) -> int:
    """Score one run folder against one dataset folder and write score.json."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 2:
        print("쓰는 법: python -m llm_lab.apps.analyst.score <실행 폴더> <데이터 폴더>", file=sys.stderr)
        return 2
    run_dir, dataset_dir = Path(arguments[0]), Path(arguments[1])
    try:
        score = score_run(run_dir, dataset_dir)
    except LabError as error:
        print(f"오류: {error.user_message}", file=sys.stderr)
        return 1
    write_json(run_dir / "score.json", score)
    print(f"{score['dataset']} · {score['model']} · 도움 {score['help_level']}: 사건 {score['events_found']}/{score['events_total']} 찾음, "
          f"헛발견 {score['false_findings']}, 원인 미특정 {score['partial']}, 확인 안 됨 {score['unverified']}")
    for row in score["events"]:
        print(f"  {row['id']} {'찾음' if row['found'] else '못 찾음'}: {row['title']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
