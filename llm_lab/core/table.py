"""
Local LLM Lab - Input Tables

역할:
- 앱이 받는 `input/` 폴더의 CSV를 읽어 표로 만든다(answer/는 절대 읽지 않는다, D-003).
- LLM에게 줄 짧은 열 요약(profile)을 만든다. 요약이 짧을수록 입력 읽는 시간이 준다(00_speed.md).
- 여러 형식의 날짜 문자열·8자리 숫자를 날짜로 읽는다.

중요 정책:
- 값 변환은 관대하게 한다: 정수 → int, 실수 → float, 빈 칸 → None, 나머지는 문자열.
- 8자리 숫자(예 20260715)는 int로 읽힌다. 날짜인지는 parse_date가 따로 판단한다(일부러 남긴 함정).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from datetime import date, datetime
from pathlib import Path
from typing import Any

from llm_lab.errors import LabError

DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y.%m.%d",
    "%Y.%m.%d %H:%M",
    "%Y/%m/%d",
    "%Y/%m/%d %H:%M",
    "%Y%m%d",
)


@dataclass
class Table:
    """One input CSV loaded into memory."""

    name: str
    columns: list[str]
    rows: list[dict[str, Any]]


def load_input_folder(dataset_dir: Path) -> dict[str, Table]:
    """Load every CSV under <dataset_dir>/input (or dataset_dir itself if it has no input/)."""
    input_dir = dataset_dir / "input" if (dataset_dir / "input").is_dir() else dataset_dir
    if input_dir.name == "answer" or input_dir.parent.name == "answer":
        raise LabError("answer 폴더는 앱에 줄 수 없습니다. input 폴더나 데이터 폴더를 주세요.")
    paths = sorted(input_dir.glob("*.csv"))
    if not paths:
        raise LabError(f"CSV 파일이 없습니다: {input_dir}")
    return {path.stem: load_csv(path) for path in paths}


def load_csv(path: Path) -> Table:
    """Read one CSV (UTF-8 with or without BOM) with lenient value conversion."""
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = list(reader.fieldnames or [])
            rows = [{name: convert_value(row.get(name, "")) for name in columns} for row in reader]
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise LabError(f"CSV를 읽을 수 없습니다: {path.name}", detail=str(error)) from error
    return Table(name=path.stem, columns=columns, rows=rows)


def convert_value(text: str | None) -> int | float | str | None:
    """Return int, float, None for blank, or the original string."""
    if text is None:
        return None
    stripped = text.strip()
    if stripped == "":
        return None
    try:
        return int(stripped)
    except ValueError:
        pass
    try:
        return float(stripped)
    except ValueError:
        return stripped


def parse_date(value: Any) -> date | None:
    """Parse a date from common text formats or an 8-digit integer; return None if not a date."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, int) and 19000101 <= value <= 21001231:
        value = str(value)
    if not isinstance(value, str):
        return None
    return _parse_date_text(value)


@lru_cache(maxsize=200_000)
def _parse_date_text(text: str) -> date | None:
    # 같은 날짜 글자가 수만 번 반복되므로 결과를 기억한다(hard_orders 집계 1회 5.5초 → 대폭 단축).
    for date_format in DATE_FORMATS:
        try:
            return datetime.strptime(text.strip(), date_format).date()
        except ValueError:
            continue
    return None


def date_column_candidates(table: Table, *, sample_size: int = 200) -> list[str]:
    """Return columns whose sampled non-blank values all parse as dates."""
    candidates = []
    for name in table.columns:
        values = [row[name] for row in table.rows[:sample_size] if row[name] is not None]
        if values and all(parse_date(value) is not None for value in values):
            candidates.append(name)
    return candidates


def profile_table(table: Table, *, sample_size: int = 3000, max_examples: int = 5) -> str:
    """Return a compact Korean column summary of a table for an LLM prompt."""
    step = max(1, len(table.rows) // sample_size)
    sample = table.rows[::step]
    lines = [f"표 {table.name}: 전체 {len(table.rows):,}행, 열 {len(table.columns)}개 (요약은 {len(sample):,}행 고르게 뽑아 계산)"]
    for name in table.columns:
        values = [row[name] for row in sample]
        filled = [value for value in values if value is not None]
        blank_percent = round(100 * (len(values) - len(filled)) / max(1, len(values)))
        distinct = len(set(filled))
        kind = _value_kind(filled)
        examples = ", ".join(str(value) for value in list(dict.fromkeys(filled))[:max_examples])
        extra = ""
        if kind == "숫자" and filled:
            extra = f", 최소 {min(filled)}, 최대 {max(filled)}"
        lines.append(f"- {name} ({kind}): 빈 값 {blank_percent}%, 서로 다른 값 {distinct}개{extra}, 예: {examples}")
    return "\n".join(lines)


def profile_dataset(tables: dict[str, Table]) -> str:
    """Return profiles of every table, separated by blank lines."""
    return "\n\n".join(profile_table(table) for table in tables.values())


def _value_kind(values: list[Any]) -> str:
    if not values:
        return "빈 열"
    if all(isinstance(value, (int, float)) for value in values):
        return "숫자"
    return "글자"
