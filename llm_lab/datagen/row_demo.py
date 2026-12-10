"""
Local LLM Lab - "LLM이 행을 직접 쓰면?" 시연

역할:
- 기본 설계도(기본 cs_tickets)의 fact 표 규칙을 로컬 LLM에게 주고 CSV 행 50개를 직접 쓰게 한다(D-002의 비교 시연).
- 걸린 시간과 토큰을 재고, 깨진 곳을 코드가 찾아 한국어 보고서로 남긴다.
  열 개수, 날짜 형식·범위·순서, 허용되지 않은 범주 값, 참조 범위, 숫자 범위·소수 자리, ID 중복·형식, 비면 안 되는 칸.
- 같은 방식으로 1만 행을 쓰면 걸릴 시간을 데이터 공장(코드 생성) 실측 시간과 나란히 보여 준다.

중요 정책:
- 행 쓰기에는 JSON 스키마를 걸지 않는다. "그냥 시키면 어떻게 되나"를 보여 주는 장면이기 때문이다.
- 검사와 계산은 모두 코드가 한다(D-004). 1만 행 시간은 이번 실측 속도로 늘려 잡은 [추정]이다.
"""

from __future__ import annotations

import csv
import io
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from llm_lab.core.agent import RunLog
from llm_lab.core.llm import LocalLLM
from llm_lab.datagen.blueprint import normalize_blueprint
from llm_lab.datagen.generator import generate_dataset
from llm_lab.errors import BlueprintError

DEMO_DAYS = 7
EXTRAPOLATION_ROWS = 10_000
MAX_EXAMPLES_PER_PROBLEM = 3
TOKENS_PER_ROW_BUDGET = 90

PROBLEM_LABELS = {
    "column_count": "열 개수 틀림(쉼표가 많거나 적음)",
    "id_format": "ID 형식 틀림",
    "id_duplicate": "ID 중복",
    "date_format": "날짜 형식 틀림",
    "date_range": "날짜 범위 밖",
    "date_order": "날짜 순서 뒤집힘",
    "category_value": "허용되지 않은 범주 값",
    "ref_value": "참조 값이 범위 밖",
    "number_format": "숫자가 아님",
    "number_range": "숫자 범위 밖",
    "number_decimals": "소수 자리 수 틀림",
    "blank_not_allowed": "비면 안 되는 칸이 빔",
}


@dataclass(frozen=True)
class ColumnRule:
    """What one CSV column must look like, derived from a normalized blueprint."""

    name: str
    kind: str
    allowed_values: tuple[str, ...] = ()
    weights: tuple[float, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    decimals: int = 0
    nullable: bool = False
    null_percent: float = 0.0
    prefix: str = ""
    start: int = 1
    date_format: str = ""
    examples: tuple[str, ...] = ()


@dataclass
class RowCheckReport:
    """Problems found by code in rows the LLM wrote directly."""

    requested_rows: int
    data_lines: int = 0
    valid_rows: int = 0
    header_seen: bool = False
    extra_text_lines: int = 0
    problems: dict[str, list[str]] = field(default_factory=dict)
    problem_counts: dict[str, int] = field(default_factory=dict)
    category_shares: dict[str, list[tuple[str, float, float]]] = field(default_factory=dict)
    number_means: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    text_variety: dict[str, tuple[int, int]] = field(default_factory=dict)

    def add_problem(self, problem_key: str, example: str) -> None:
        """Count one problem and keep a few examples."""
        self.problem_counts[problem_key] = self.problem_counts.get(problem_key, 0) + 1
        examples = self.problems.setdefault(problem_key, [])
        if len(examples) < MAX_EXAMPLES_PER_PROBLEM:
            examples.append(example)


@dataclass
class RowDemoResult:
    """Timing, tokens, check report and extrapolation of one row-writing demo run."""

    blueprint_name: str
    table_name: str
    report: RowCheckReport
    raw_text: str
    llm_seconds: float
    predicted_tokens: int
    prompt_tokens: int
    finish_reason: str
    factory_seconds: float
    factory_rows: int


def build_column_rules(blueprint: dict[str, Any], table_name: str) -> list[ColumnRule]:
    """Return CSV column rules for a fact table of a normalized blueprint (date column first)."""
    table_by_name = {table["name"]: table for table in blueprint["tables"]}
    table = table_by_name[table_name]
    rules = [ColumnRule(name=table["date_column"]["name"], kind="date", date_format=table["date_column"]["format"])]
    for column in table["columns"]:
        kind = column["kind"]
        nullable = column.get("null_percent", 0) > 0
        null_percent = float(column.get("null_percent", 0))
        if kind == "id":
            rules.append(ColumnRule(name=column["name"], kind="id", prefix=column["prefix"], start=column["start"]))
        elif kind == "category":
            labels = tuple(str(label) for label in column["values"])
            weights = tuple(float(weight) for weight in column["values"].values())
            rules.append(
                ColumnRule(
                    name=column["name"], kind="category", allowed_values=labels, weights=weights,
                    nullable=nullable, null_percent=null_percent,
                )
            )
        elif kind == "ref":
            rules.append(
                ColumnRule(
                    name=column["name"], kind="ref", allowed_values=_ref_values(table_by_name, column),
                    nullable=nullable, null_percent=null_percent,
                )
            )
        elif kind == "number":
            rules.append(
                ColumnRule(
                    name=column["name"], kind="number", minimum=column["min"], maximum=column["max"],
                    mean=column["mean"], decimals=column["decimals"], nullable=nullable, null_percent=null_percent,
                )
            )
        elif kind == "text":
            rules.append(
                ColumnRule(
                    name=column["name"], kind="text", examples=_text_examples(column),
                    nullable=nullable, null_percent=null_percent,
                )
            )
    return rules


def build_row_messages(
    blueprint: dict[str, Any], rules: list[ColumnRule], *, row_count: int, demo_start: date
) -> list[dict[str, str]]:
    """Return chat messages asking the LLM to write row_count CSV rows directly."""
    demo_end = demo_start + timedelta(days=DEMO_DAYS - 1)
    rule_lines = []
    for rule in rules:
        rule_lines.append(f"- {rule.name}: {_describe_rule(rule, demo_start, demo_end)}")
    header = ",".join(rule.name for rule in rules)
    user_message = (
        f"데이터: {blueprint['title']}\n"
        f"아래 규칙대로 CSV 데이터 {row_count}행을 쓰세요. 첫 줄은 머리글 `{header}` 입니다.\n"
        + "\n".join(rule_lines)
        + "\n- 글에는 쉼표(,)를 쓰지 마세요.\n"
        f"- 머리글 다음에 정확히 {row_count}행. 설명이나 코드 블록(```) 없이 CSV만 쓰세요."
    )
    return [
        {"role": "system", "content": "당신은 가상의 업무 데이터를 CSV로 씁니다. 요청한 CSV만 출력합니다."},
        {"role": "user", "content": user_message},
    ]


def check_rows(
    text: str, rules: list[ColumnRule], *, requested_rows: int, demo_start: date, demo_days: int = DEMO_DAYS
) -> RowCheckReport:
    """Check LLM-written CSV text against the column rules and return every problem found."""
    report = RowCheckReport(requested_rows=requested_rows)
    header = [rule.name for rule in rules]
    demo_end = demo_start + timedelta(days=demo_days)
    seen_ids: set[str] = set()
    previous_timestamp: datetime | None = None
    category_counts: dict[str, Counter[str]] = {rule.name: Counter() for rule in rules if rule.kind == "category"}
    number_values: dict[str, list[float]] = {rule.name: [] for rule in rules if rule.kind == "number"}
    text_values: dict[str, list[str]] = {rule.name: [] for rule in rules if rule.kind == "text"}

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("```"):
            report.extra_text_lines += 1
            continue
        fields = next(csv.reader(io.StringIO(stripped)))
        fields = [value.strip() for value in fields]
        if fields == header:
            report.header_seen = True
            continue
        report.data_lines += 1
        line_number = report.data_lines
        if len(fields) != len(rules):
            report.add_problem("column_count", f"{line_number}행: 열 {len(fields)}개 → `{stripped[:80]}`")
            continue
        row_ok = True
        for rule, value in zip(rules, fields):
            problem = _check_value(rule, value, demo_start=demo_start, demo_end=demo_end)
            if rule.kind == "id" and not problem:
                if value in seen_ids:
                    problem = ("id_duplicate", value)
                seen_ids.add(value)
            if rule.kind == "date" and not problem:
                timestamp = datetime.strptime(value, rule.date_format)
                if previous_timestamp and timestamp < previous_timestamp:
                    problem = ("date_order", f"{previous_timestamp.strftime(rule.date_format)} 다음에 {value}")
                previous_timestamp = timestamp
            if problem:
                row_ok = False
                report.add_problem(problem[0], f"{line_number}행 {rule.name}: {problem[1]}")
                continue
            if value and rule.kind == "category":
                category_counts[rule.name][value] += 1
            if value and rule.kind == "number":
                number_values[rule.name].append(float(value))
            if value and rule.kind == "text":
                text_values[rule.name].append(value)
        if row_ok:
            report.valid_rows += 1

    for rule in rules:
        if rule.kind == "category":
            counts = category_counts[rule.name]
            total = sum(counts.values()) or 1
            weight_total = sum(rule.weights) or 1
            report.category_shares[rule.name] = [
                (label, round(weight / weight_total * 100, 1), round(counts[label] / total * 100, 1))
                for label, weight in zip(rule.allowed_values, rule.weights)
            ]
        elif rule.kind == "number":
            values = number_values[rule.name]
            report.number_means[rule.name] = (rule.mean, round(statistics.fmean(values), 2) if values else None)
        elif rule.kind == "text":
            values = text_values[rule.name]
            report.text_variety[rule.name] = (len(set(values)), len(values))
    return report


def run_row_demo(
    llm: LocalLLM,
    payload: dict[str, Any],
    *,
    log: RunLog,
    row_count: int = 50,
    temperature: float = 0.7,
) -> RowDemoResult:
    """Ask the LLM for row_count CSV rows, check them with code and time the data factory for comparison."""
    blueprint = normalize_blueprint(payload)
    table_name = _fact_table_name(blueprint)
    rules = build_column_rules(blueprint, table_name)
    demo_start = date.fromisoformat(blueprint["start_date"])
    messages = build_row_messages(blueprint, rules, row_count=row_count, demo_start=demo_start)
    log.record("rowdemo.prompt", prompt=messages[-1]["content"])
    reply = llm.chat(messages, max_tokens=row_count * TOKENS_PER_ROW_BUDGET + 200, temperature=temperature)
    log.record_reply("rowdemo.rows", 1, reply)
    report = check_rows(reply.text, rules, requested_rows=row_count, demo_start=demo_start)
    log.record("rowdemo.checked", valid_rows=report.valid_rows, problem_counts=report.problem_counts)

    factory_started = time.perf_counter()
    dataset = generate_dataset(payload)
    factory_seconds = time.perf_counter() - factory_started
    factory_rows = sum(len(table.rows) + len(table.holdout_rows) for table in dataset.tables.values())
    return RowDemoResult(
        blueprint_name=blueprint["name"],
        table_name=table_name,
        report=report,
        raw_text=reply.text,
        llm_seconds=reply.timings.wall_seconds,
        predicted_tokens=reply.timings.predicted_tokens,
        prompt_tokens=reply.timings.prompt_tokens,
        finish_reason=reply.finish_reason,
        factory_seconds=round(factory_seconds, 2),
        factory_rows=factory_rows,
    )


def extrapolate(result: RowDemoResult, *, target_rows: int = EXTRAPOLATION_ROWS, context_size: int = 8192) -> dict[str, Any]:
    """Return the estimated cost of writing target_rows rows the same way vs the data factory."""
    written_rows = max(result.report.data_lines, 1)
    seconds_per_row = result.llm_seconds / written_rows
    tokens_per_row = result.predicted_tokens / written_rows
    usable_output_tokens = max(context_size - result.prompt_tokens, 1)
    rows_per_call = max(int(usable_output_tokens / max(tokens_per_row, 1)), 1)
    valid_share = result.report.valid_rows / written_rows
    factory_rows_per_second = result.factory_rows / max(result.factory_seconds, 0.01)
    return {
        "target_rows": target_rows,
        "llm_seconds": round(seconds_per_row * target_rows),
        "llm_tokens": round(tokens_per_row * target_rows),
        "llm_calls_needed": -(-target_rows // rows_per_call),
        "llm_valid_rows": round(valid_share * target_rows),
        "factory_seconds": round(target_rows / factory_rows_per_second, 2),
        "factory_rows_per_second": round(factory_rows_per_second),
    }


def format_report(result: RowDemoResult, *, model_name: str, extrapolation: dict[str, Any]) -> str:
    """Return a short Korean Markdown report of the row demo."""
    report = result.report
    lines = [
        f"# LLM 직접 행 쓰기 시연 — {result.blueprint_name}.{result.table_name}, {model_name}",
        "",
        "## 결과 [실측, 이 PC CPU]",
        "",
        f"- 요청 {report.requested_rows}행 → 쓴 데이터 줄 {report.data_lines}개, 문제없는 행 **{report.valid_rows}개**",
        f"- 걸린 시간 {result.llm_seconds:.1f}초, 답 토큰 {result.predicted_tokens:,}개(행당 {result.predicted_tokens / max(report.data_lines, 1):.0f}토큰), 입력 토큰 {result.prompt_tokens:,}개",
        f"- 끝난 이유: `{result.finish_reason}`" + (" (길이 한도에서 잘림)" if result.finish_reason == "length" else ""),
        f"- 머리글 {'있음' if report.header_seen else '없음'}, 코드 블록 등 군더더기 줄 {report.extra_text_lines}개",
        "",
        "## 코드가 찾은 문제",
        "",
    ]
    if not report.problem_counts:
        lines.append("- 없음")
    for problem_key, count in sorted(report.problem_counts.items(), key=lambda item: -item[1]):
        lines.append(f"- {PROBLEM_LABELS[problem_key]}: {count}건")
        lines.extend(f"  - 예: {example}" for example in report.problems[problem_key])
    lines += ["", "## 분포가 설계와 맞나", ""]
    for column_name, shares in report.category_shares.items():
        share_text = ", ".join(f"{label} {designed}%→{written}%" for label, designed, written in shares)
        lines.append(f"- {column_name}(설계→LLM): {share_text}")
    for column_name, (designed_mean, written_mean) in report.number_means.items():
        lines.append(f"- {column_name} 평균(설계→LLM): {designed_mean} → {written_mean}")
    for column_name, (distinct_count, total_count) in report.text_variety.items():
        lines.append(f"- {column_name}: {total_count}개 중 서로 다른 글 {distinct_count}개")
    lines += [
        "",
        f"## 1만 행을 이렇게 쓰면 [추정, 이번 실측 속도로 늘려 잡음]",
        "",
        "| 방식 | 시간 | 비고 |",
        "|---|---|---|",
        f"| LLM이 직접 | 약 {extrapolation['llm_seconds'] / 60:.0f}분({extrapolation['llm_seconds'] / 3600:.1f}시간) | "
        f"답 토큰 약 {extrapolation['llm_tokens']:,}개, 문맥 한도 때문에 최소 {extrapolation['llm_calls_needed']}번 나눠 불러야 함. "
        f"이번 비율이면 문제없는 행은 약 {extrapolation['llm_valid_rows']:,}개 |",
        f"| 데이터 공장(코드) | 약 {extrapolation['factory_seconds']}초 | 이번에 {result.factory_rows:,}행을 {result.factory_seconds}초에 만든 속도 [실측]. 숨긴 사건·같은 시드 재생성 보장 |",
        "",
        "나눠 부르면 호출마다 ID 이어 붙이기, 날짜 순서, 범주 비중을 LLM이 기억하지 못해 일관성이 더 깨집니다 [추정].",
    ]
    return "\n".join(lines) + "\n"


def result_payload(result: RowDemoResult, *, extrapolation: dict[str, Any]) -> dict[str, Any]:
    """Return the machine-readable summary of a row demo for result.json."""
    report = result.report
    return {
        "blueprint": result.blueprint_name,
        "table": result.table_name,
        "requested_rows": report.requested_rows,
        "data_lines": report.data_lines,
        "valid_rows": report.valid_rows,
        "success": report.valid_rows == report.requested_rows and report.data_lines == report.requested_rows,
        "problem_counts": report.problem_counts,
        "finish_reason": result.finish_reason,
        "llm_seconds": result.llm_seconds,
        "predicted_tokens": result.predicted_tokens,
        "prompt_tokens": result.prompt_tokens,
        "factory_seconds": result.factory_seconds,
        "factory_rows": result.factory_rows,
        "extrapolation": extrapolation,
    }


def _check_value(rule: ColumnRule, value: str, *, demo_start: date, demo_end: date) -> tuple[str, str] | None:
    if value == "":
        return None if rule.nullable else ("blank_not_allowed", "빈 칸")
    if rule.kind == "id":
        number_text = value[len(rule.prefix):] if value.startswith(rule.prefix) else ""
        if not number_text.isdigit():
            return ("id_format", f"'{value}'(기대 형식 {rule.prefix}{rule.start})")
        return None
    if rule.kind == "date":
        try:
            timestamp = datetime.strptime(value, rule.date_format)
        except ValueError:
            return ("date_format", f"'{value}'")
        if not demo_start <= timestamp.date() < demo_end:
            return ("date_range", f"'{value}'")
        return None
    if rule.kind in ("category", "ref"):
        if value not in rule.allowed_values:
            return ("category_value" if rule.kind == "category" else "ref_value", f"'{value}'")
        return None
    if rule.kind == "number":
        try:
            number = float(value)
        except ValueError:
            return ("number_format", f"'{value}'")
        if rule.minimum is not None and rule.maximum is not None and not rule.minimum <= number <= rule.maximum:
            return ("number_range", f"{value}(허용 {_plain(rule.minimum)}~{_plain(rule.maximum)})")
        written_decimals = len(value.split(".", 1)[1]) if "." in value else 0
        if written_decimals > rule.decimals:
            return ("number_decimals", f"{value}(소수 {rule.decimals}자리까지)")
        return None
    return None


def _describe_rule(rule: ColumnRule, demo_start: date, demo_end: date) -> str:
    blank_note = f" 약 {rule.null_percent:.0f}%는 빈 칸." if rule.nullable else ""
    if rule.kind == "date":
        sample = datetime.combine(demo_start, datetime.min.time()).replace(hour=9, minute=5).strftime(rule.date_format)
        return f"형식 예: {sample}. {demo_start.isoformat()}~{demo_end.isoformat()} 사이, 위에서 아래로 시간순."
    if rule.kind == "id":
        return f"{rule.prefix}{rule.start}부터 1씩 늘어나는 고유 번호."
    if rule.kind == "category":
        weight_total = sum(rule.weights) or 1
        shares = ", ".join(f"{label} {weight / weight_total * 100:.0f}%" for label, weight in zip(rule.allowed_values, rule.weights))
        return f"다음 값 중 하나(비중): {shares}.{blank_note}"
    if rule.kind == "ref":
        if all(value.isdigit() for value in rule.allowed_values):
            numbers = sorted(int(value) for value in rule.allowed_values)
            return f"{numbers[0]}~{numbers[-1]} 사이 정수.{blank_note}"
        return f"다음 값 중 하나: {', '.join(rule.allowed_values)}.{blank_note}"
    if rule.kind == "number":
        return (
            f"{_plain(rule.minimum)}~{_plain(rule.maximum)} 사이 숫자, 평균 약 {_plain(rule.mean)}, "
            f"소수 {rule.decimals}자리.{blank_note}"
        )
    return f"짧은 한국어 글. 예: {' / '.join(rule.examples)}.{blank_note}"


def _ref_values(table_by_name: dict[str, dict[str, Any]], column: dict[str, Any]) -> tuple[str, ...]:
    target = table_by_name[column["table"]]
    target_column = next(item for item in target["columns"] if item["name"] == column["column"])
    if target_column["kind"] == "id":
        return tuple(
            f"{target_column['prefix']}{target_column['start'] + offset}" for offset in range(target["rows"])
        )
    if target_column["kind"] == "category":
        return tuple(str(label) for label in target_column["values"])
    raise BlueprintError(
        f"시연은 id·category 열을 참조하는 열만 다룹니다('{column['name']}').", detail=str(target_column["kind"])
    )


def _text_examples(column: dict[str, Any]) -> tuple[str, ...]:
    if column.get("samples"):
        return tuple(column["samples"][:3])
    samples_by = column.get("samples_by") or {}
    examples = [texts[0] for texts in samples_by.get("samples", {}).values() if texts]
    return tuple(examples[:4])


def _fact_table_name(blueprint: dict[str, Any]) -> str:
    forecast = blueprint.get("forecast")
    if forecast:
        return forecast["table"]
    return next(table["name"] for table in blueprint["tables"] if table["kind"] == "fact")


def _plain(value: float | None) -> str:
    if value is None:
        return "?"
    return str(int(value)) if float(value).is_integer() else str(value)
