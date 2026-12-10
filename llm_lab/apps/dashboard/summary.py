"""
Dashboard - Facts Table and 3-Line Summary

역할:
- 코드가 계산한 숫자만 모은 짧은 "사실 표"를 만든다. LLM은 이 표만 보고 해설 3줄을 쓴다.
- 해설에 사실 표에 없는 숫자가 나오면(지어낸 숫자) 고치라고 돌려준다.
- 끝내 통과하지 못하면 코드가 사실 표에서 3줄을 만든다(기본값).

숫자 대조 규칙:
- 해설과 사실 표에서 숫자를 뽑아 쉼표를 빼고 비교한다. 사실 표의 소수는 반올림한 정수·소수 한 자리도 허용한다.
- 날짜 "2026-08-18"은 2026, 8, 18로 쪼개져 허용되므로 "8월 18일"로 써도 된다. 1~3은 늘 허용한다(줄 번호 등).
"""

from __future__ import annotations

import math
import re
from typing import Any

from llm_lab.apps.dashboard.design import FOREIGN_SCRIPT

NUMBER_PATTERN = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
SUMMARY_LINES = 3
SUMMARY_MAX_CHARS = 90

SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "items": {"type": "string", "maxLength": SUMMARY_MAX_CHARS},
            "minItems": SUMMARY_LINES,
            "maxItems": SUMMARY_LINES,
        }
    },
    "required": ["lines"],
    "additionalProperties": False,
}


def summary_task_text(facts_text: str) -> str:
    """Return the user instruction for the summary step."""
    return "\n".join(
        [
            "아래는 코드가 계산한 대시보드의 사실 표입니다.",
            facts_text,
            "",
            f"이 사실만 써서 한국어 해설 {SUMMARY_LINES}줄을 쓰세요. 줄마다 {SUMMARY_MAX_CHARS}자 이내.",
            "사실 표에 없는 숫자는 쓰지 마세요(계산해서 새 숫자를 만들지 마세요). 튀는 날이 있으면 먼저 말하세요.",
        ]
    )


def build_facts(
    *,
    dataset_line: str,
    kpi_values: list[tuple[str, str]],
    anomalies: list[dict[str, Any]],
    bar_leaders: list[str],
    max_anomalies: int = 6,
) -> str:
    """Return a compact Korean facts table built only from code-computed numbers."""
    lines = [f"- 데이터: {dataset_line}"]
    lines.extend(f"- KPI {title}: {value}" for title, value in kpi_values)
    strongest = sorted(anomalies, key=lambda record: abs(record["z"]), reverse=True)[:max_anomalies]
    if strongest:
        lines.append("- 튀는 날(같은 요일 평소 값과 비교):")
        lines.extend(f"  - {anomaly_sentence(record)}" for record in strongest)
    else:
        lines.append("- 튀는 날: 없음")
    lines.extend(f"- {leader}" for leader in bar_leaders)
    return "\n".join(lines)


def anomaly_sentence(record: dict[str, Any]) -> str:
    """Return one Korean fact line for a flagged day or stretch."""
    when = record["date"] if record["kind"] == "day" else f"{record['start']}~{record['end']} 7일 평균"
    where = record["chart_title"] + (f" · {record['series']}" if record["series"] != "전체" else "")
    ratio = record["value"] / record["baseline"] if record["baseline"] else 0.0
    return (
        f"{when} | {where} | 값 {format_number(record['value'])} | 평소 {format_number(record['baseline'])} | "
        f"{record['change_percent']:+.0f}% ({ratio:.1f}배)"
    )


def summary_issues(data: Any, facts_text: str) -> list[str]:
    """Return issues: wrong shape, foreign script, or numbers that are not in the facts table."""
    if not isinstance(data, dict) or not isinstance(data.get("lines"), list):
        return ["{\"lines\": [3줄]} 형식으로 답하세요."]
    lines = data["lines"]
    issues = []
    if len(lines) != SUMMARY_LINES:
        issues.append(f"해설은 정확히 {SUMMARY_LINES}줄이어야 합니다.")
    allowed = allowed_numbers(facts_text)
    for number, line in enumerate(lines, start=1):
        if not isinstance(line, str) or not line.strip():
            issues.append(f"{number}번째 줄이 비었습니다.")
            continue
        if FOREIGN_SCRIPT.search(line):
            issues.append(f"{number}번째 줄에 한자·일본 글자가 있습니다. 한국어로만 쓰세요.")
        invented = [text for text in NUMBER_PATTERN.findall(line) if _normalize(text) not in allowed]
        if invented:
            issues.append(f"{number}번째 줄의 숫자 {', '.join(invented)}는 사실 표에 없습니다. 사실 표의 숫자만 쓰세요.")
    return issues


def allowed_numbers(facts_text: str) -> set[str]:
    """Return normalized number strings allowed in the summary."""
    allowed = {"1", "2", "3"}
    for text in NUMBER_PATTERN.findall(facts_text):
        normalized = _normalize(text)
        allowed.add(normalized)
        value = float(normalized)
        allowed.add(_normalize(str(math.floor(value + 0.5))))
        allowed.add(_normalize(f"{value:.1f}"))
        allowed.add(_normalize(str(int(value))))
    return allowed


def default_summary(*, dataset_line: str, kpi_values: list[tuple[str, str]], anomalies: list[dict[str, Any]], bar_leaders: list[str]) -> list[str]:
    """Return a code-made 3-line summary from the same facts (fallback)."""
    kpi_text = ", ".join(f"{title} {value}" for title, value in kpi_values[:3])
    lines = [f"{dataset_line}. {kpi_text}."]
    strongest = sorted(anomalies, key=lambda record: abs(record["z"]), reverse=True)
    for record in strongest[:2]:
        lines.append("튀는 날: " + anomaly_sentence(record))
    lines.extend(bar_leaders)
    while len(lines) < SUMMARY_LINES:
        lines.append("특이점이 더 없습니다.")
    return [line[: SUMMARY_MAX_CHARS * 2] for line in lines[:SUMMARY_LINES]]


def format_number(value: float | int) -> str:
    """Return a plain number without thousands separators (ints as ints, floats with up to 2 decimals)."""
    if isinstance(value, float) and not value.is_integer():
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return str(int(value))


def _normalize(text: str) -> str:
    cleaned = text.replace(",", "")
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    return cleaned.lstrip("0") or "0"
