"""
Local LLM Lab - Row Generator

역할:
- 정규화된 설계도에서 표별 행을 만든다. LLM을 쓰지 않는다(D-002, D-007).
- 숨긴 사건(volume·metric·drop)을 행에 심고, 예측 검증 구간(holdout)을 떼어 낸다.

중요 정책:
- 같은 설계도와 같은 seed면 언제나 같은 행이 나온다. 난수는 random.Random(seed) 하나만 쓴다.
- dimension 표를 먼저 만들고, fact 표는 날짜 순서대로 만든다.
- fact 표의 id는 시간순 정렬 뒤에 붙인다. drop 사건으로 빠진 행은 id가 비어 보인다(일부러 남기는 흔적).

- text 열의 compose는 조각마다 난수를 쓰므로, compose가 없는 기존 설계도의 난수 순서는 바뀌지 않는다.

주의:
- 행 dict의 `_ts`(datetime) 키는 내부용이라 CSV에 쓰지 않는다.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any

from llm_lab.datagen.blueprint import blueprint_dates, normalize_blueprint
from llm_lab.errors import GenerationError

INTERNAL_TIMESTAMP_KEY = "_ts"


@dataclass
class GeneratedTable:
    """Rows of one table plus the rows held back for forecast scoring."""

    name: str
    kind: str
    column_names: list[str]
    rows: list[dict[str, Any]]
    holdout_rows: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class GeneratedDataset:
    """All tables generated from one normalized blueprint."""

    blueprint: dict[str, Any]
    tables: dict[str, GeneratedTable]


def generate_dataset(payload: dict[str, Any], *, seed: int | None = None) -> GeneratedDataset:
    """Validate a blueprint and generate every table from it deterministically."""
    blueprint = normalize_blueprint(payload)
    if seed is not None:
        blueprint["seed"] = seed
    rng = random.Random(blueprint["seed"])
    dates = blueprint_dates(blueprint)
    tables: dict[str, GeneratedTable] = {}
    ref_values: dict[tuple[str, str], list[Any]] = {}

    for table in blueprint["tables"]:
        if table["kind"] == "dimension":
            generated = _generate_dimension(table, rng, ref_values)
            tables[table["name"]] = generated
            for column_name in generated.column_names:
                ref_values[(table["name"], column_name)] = [row[column_name] for row in generated.rows]

    holdout_start = _holdout_start(blueprint, dates)
    for table in blueprint["tables"]:
        if table["kind"] != "fact":
            continue
        table_events = [event for event in blueprint["events"] if event["table"] == table["name"]]
        generated = _generate_fact(table, table_events, dates, rng, ref_values)
        if holdout_start is not None and blueprint["forecast"]["table"] == table["name"]:
            generated.holdout_rows = [row for row in generated.rows if row[INTERNAL_TIMESTAMP_KEY].date() >= holdout_start]
            generated.rows = [row for row in generated.rows if row[INTERNAL_TIMESTAMP_KEY].date() < holdout_start]
        tables[table["name"]] = generated
    return GeneratedDataset(blueprint=blueprint, tables=tables)


def holdout_start_date(blueprint: dict[str, Any]) -> date | None:
    """Return the first held-back date of a normalized blueprint, if it has a forecast."""
    return _holdout_start(blueprint, blueprint_dates(blueprint))


def event_dates(event: dict[str, Any]) -> list[date]:
    """Return the calendar dates an event is active on."""
    event_start = date.fromisoformat(event["start"])
    return [event_start + timedelta(days=offset) for offset in range(event["days"])]


def row_matches(row: dict[str, Any], filters: dict[str, Any]) -> bool:
    """Return True when every filter column equals the row value (compared as text)."""
    return all(str(row.get(column_name)) == str(filter_value) for column_name, filter_value in filters.items())


def _holdout_start(blueprint: dict[str, Any], dates: list[date]) -> date | None:
    forecast = blueprint.get("forecast")
    if not forecast:
        return None
    return dates[len(dates) - forecast["holdout_days"]]


def _generate_dimension(
    table: dict[str, Any], rng: random.Random, ref_values: dict[tuple[str, str], list[Any]]
) -> GeneratedTable:
    column_names = [column["name"] for column in table["columns"]]
    rows = []
    for row_index in range(table["rows"]):
        row = _make_row(table["columns"], rng, ref_values, overrides={})
        _assign_ids(table["columns"], row, row_index)
        rows.append(row)
    return GeneratedTable(name=table["name"], kind="dimension", column_names=column_names, rows=rows)


def _generate_fact(
    table: dict[str, Any],
    table_events: list[dict[str, Any]],
    dates: list[date],
    rng: random.Random,
    ref_values: dict[tuple[str, str], list[Any]],
) -> GeneratedTable:
    daily = table["daily"]
    date_column = table["date_column"]
    columns = table["columns"]
    event_days = {event["id"]: set(event_dates(event)) for event in table_events}
    for event in table_events:
        _typed_overrides(table, event["filter"], ref_values)
    hours = list(range(24))
    all_rows: list[dict[str, Any]] = []

    for day_index, day in enumerate(dates):
        expected = daily["base"] * daily["weekday_factors"][day.weekday()]
        expected *= (1 + daily["trend_percent_per_week"] / 100) ** (day_index / 7)
        count = max(0, round(expected * max(0.0, rng.gauss(1.0, daily["noise_percent"] / 100))))
        day_rows = [_make_row(columns, rng, ref_values, overrides={}) for _ in range(count)]

        for event in table_events:
            if event["kind"] != "volume" or day not in event_days[event["id"]]:
                continue
            matching_count = sum(1 for row in day_rows if row_matches(row, event["filter"]))
            if event["factor"] >= 1:
                expected_matching = _expected_share(table, event["filter"], ref_values) * count
                extra_count = round(max(matching_count, expected_matching) * (event["factor"] - 1))
                overrides = _typed_overrides(table, event["filter"], ref_values)
                day_rows.extend(_make_row(columns, rng, ref_values, overrides=overrides) for _ in range(extra_count))
            else:
                day_rows = [
                    row for row in day_rows if not row_matches(row, event["filter"]) or rng.random() < event["factor"]
                ]

        for row in day_rows:
            hour = rng.choices(hours, weights=date_column["hour_weights"])[0]
            row[INTERNAL_TIMESTAMP_KEY] = datetime.combine(day, time(hour, rng.randrange(60), rng.randrange(60)))
        all_rows.extend(day_rows)

    all_rows.sort(key=lambda row: row[INTERNAL_TIMESTAMP_KEY])
    for row_index, row in enumerate(all_rows):
        _assign_ids(columns, row, row_index)
        row[date_column["name"]] = row[INTERNAL_TIMESTAMP_KEY].strftime(date_column["format"])

    number_columns = {column["name"]: column for column in columns if column["kind"] == "number"}
    for event in table_events:
        active_days = event_days[event["id"]]
        if event["kind"] == "metric":
            column = number_columns[event["column"]]
            for row in all_rows:
                value = row.get(event["column"])
                if value is not None and row[INTERNAL_TIMESTAMP_KEY].date() in active_days and row_matches(row, event["filter"]):
                    row[event["column"]] = _round_number(max(column["min"], value * event["factor"]), column["decimals"])
        elif event["kind"] == "drop":
            keep_probability = 1 - event["percent"] / 100
            all_rows = [
                row
                for row in all_rows
                if row[INTERNAL_TIMESTAMP_KEY].date() not in active_days
                or not row_matches(row, event["filter"])
                or rng.random() < keep_probability
            ]

    column_names = [date_column["name"]] + [column["name"] for column in columns]
    if not all_rows:
        raise GenerationError(f"표 '{table['name']}'에 만들어진 행이 없습니다. daily.base를 확인해 주세요.")
    return GeneratedTable(name=table["name"], kind="fact", column_names=column_names, rows=all_rows)


def _make_row(
    columns: list[dict[str, Any]],
    rng: random.Random,
    ref_values: dict[tuple[str, str], list[Any]],
    *,
    overrides: dict[str, Any],
) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for column in columns:
        name = column["name"]
        if name in overrides:
            row[name] = overrides[name]
            continue
        if column["kind"] == "id":
            row[name] = None
            continue
        is_null = column["null_percent"] > 0 and rng.random() * 100 < column["null_percent"]
        value = _column_value(column, row, rng, ref_values)
        row[name] = None if is_null else value
    return row


def _column_value(
    column: dict[str, Any],
    row: dict[str, Any],
    rng: random.Random,
    ref_values: dict[tuple[str, str], list[Any]],
) -> Any:
    kind = column["kind"]
    if kind == "category":
        labels = list(column["values"])
        return rng.choices(labels, weights=list(column["values"].values()))[0]
    if kind == "number":
        mean = column["mean"]
        factor_by = column.get("factor_by")
        if factor_by:
            mean *= factor_by["factors"].get(str(row.get(factor_by["column"])), 1)
        if column["distribution"] == "lognormal" and mean > 0:
            sigma_squared = math.log(1 + (column["sd"] / mean) ** 2)
            value = rng.lognormvariate(math.log(mean) - sigma_squared / 2, math.sqrt(sigma_squared))
        else:
            value = rng.gauss(mean, column["sd"])
        return _round_number(min(column["max"], max(column["min"], value)), column["decimals"])
    if kind == "ref":
        return rng.choice(ref_values[(column["table"], column["column"])])
    if kind == "text":
        if "compose" in column:
            return _compose_text(column["compose"], row, rng)
        samples_by = column.get("samples_by")
        if samples_by:
            texts = samples_by["samples"].get(str(row.get(samples_by["column"])))
            if texts:
                return rng.choice(texts)
        return rng.choice(column["samples"]) if column.get("samples") else ""
    raise GenerationError(detail=f"unsupported column kind {kind!r}")


def _compose_text(compose: dict[str, Any], row: dict[str, Any], rng: random.Random) -> str:
    """Join one snippet per part (keyed parts follow earlier column values); empty snippets are skipped."""
    snippets: list[str] = []
    for part in compose["parts"]:
        if part.get("percent", 100) < 100 and rng.random() * 100 >= part["percent"]:
            snippets.append("")
            continue
        if part.get("by"):
            key = "|".join(str(row.get(name)) for name in part["by"])
            choices = part["pick"].get(key) or [""]
        else:
            choices = part["pick"]
        snippets.append(rng.choice(choices))
    if compose.get("shuffle_middle") and len(snippets) > 3:
        middle = snippets[1:-1]
        rng.shuffle(middle)
        snippets = [snippets[0], *middle, snippets[-1]]
    return compose.get("separator", " ").join(snippet for snippet in snippets if snippet)


def _assign_ids(columns: list[dict[str, Any]], row: dict[str, Any], row_index: int) -> None:
    for column in columns:
        if column["kind"] == "id":
            number = column["start"] + row_index
            row[column["name"]] = f"{column['prefix']}{number}" if column["prefix"] else number


def _expected_share(
    table: dict[str, Any], filters: dict[str, Any], ref_values: dict[tuple[str, str], list[Any]]
) -> float:
    column_by_name = {column["name"]: column for column in table["columns"]}
    share = 1.0
    for column_name, filter_value in filters.items():
        column = column_by_name[column_name]
        if column["kind"] == "category":
            weights = {str(label): weight for label, weight in column["values"].items()}
            share *= weights.get(str(filter_value), 0) / sum(weights.values())
        elif column["kind"] == "ref":
            share *= 1 / max(1, len(ref_values[(column["table"], column["column"])]))
    return share


def _typed_overrides(
    table: dict[str, Any], filters: dict[str, Any], ref_values: dict[tuple[str, str], list[Any]]
) -> dict[str, Any]:
    """Return filter values converted to the same Python type the generator stores."""
    column_by_name = {column["name"]: column for column in table["columns"]}
    overrides: dict[str, Any] = {}
    for column_name, filter_value in filters.items():
        column = column_by_name[column_name]
        candidates = (
            ref_values[(column["table"], column["column"])] if column["kind"] == "ref" else list(column["values"])
        )
        typed_value = next((candidate for candidate in candidates if str(candidate) == str(filter_value)), None)
        if typed_value is None:
            raise GenerationError(f"사건 filter의 '{column_name}' 값 '{filter_value}'이 실제 값 목록에 없습니다.")
        overrides[column_name] = typed_value
    return overrides


def _round_number(value: float, decimals: int) -> float | int:
    return int(round(value)) if decimals == 0 else round(value, decimals)
