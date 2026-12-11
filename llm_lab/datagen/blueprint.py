"""
Local LLM Lab - Data Blueprint

역할:
- 데이터 설계도(JSON)를 검사하고, 기본값을 채운 정규화본을 돌려준다.
- 사람이 쓴 설계도와 로컬 LLM이 쓴 설계도를 같은 규칙으로 검사한다.

중요 정책:
- 문제는 하나만 보고 멈추지 않고 모두 모아 한국어 목록으로 돌려준다.
  LLM에게 그대로 돌려줘 고치게 하는 용도이기 때문이다(D-004).
- 설계도는 영속 JSON이므로 dataclass로 감싸지 않고 dict + normalize 함수로 다룬다.

설계도 형식:
- docs/DATAGEN.md 참고. 표 종류는 fact(날짜별로 행이 생김)와 dimension(고정 행 수).
- 열 종류: id, category, number, ref, text. fact 표의 날짜 열은 date_column으로 따로 정한다.
- 숨긴 사건 종류: volume(건수 배율), metric(수치 배율), drop(행 누락).
- 열 선택 사항 `hidden: true`: 그 열은 input/에 쓰지 않고 answer/hidden_<표>.csv에만 쓴다(정답 라벨용, D-011).
- text 열의 `compose`: 여러 조각(앞 열 값에 따라 고르는 조각 포함)을 이어 붙여 글을 만든다(VOC 문의 글용).

주의:
- 새 선택 사항은 설계도에 있을 때만 검사하고 기본값을 채우지 않는다.
  기본값을 넣으면 정규화본(answer/blueprint.json)이 바뀌어 기존 설계도의 결과가 같은 바이트로 나오지 않는다.
"""

from __future__ import annotations

import copy
import re
from datetime import date, timedelta
from typing import Any

from llm_lab.errors import BlueprintError

TABLE_KINDS = ("fact", "dimension")
COLUMN_KINDS = ("id", "category", "number", "ref", "text")
EVENT_KINDS = ("volume", "metric", "drop")
DISTRIBUTIONS = ("normal", "lognormal")
SLUG_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
MAX_DAYS = 730
MAX_DIMENSION_ROWS = 5000
MAX_EXPECTED_ROWS = 500_000
DEFAULT_HOUR_WEIGHTS = [0, 0, 0, 0, 0, 0, 0, 1, 3, 6, 7, 7, 5, 6, 7, 7, 6, 5, 3, 2, 2, 1, 1, 0]


def normalize_blueprint(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a validated, defaults-filled copy of a blueprint or raise BlueprintError."""
    if not isinstance(payload, dict):
        raise BlueprintError("설계도는 JSON 객체여야 합니다.", detail=f"got {type(payload).__name__}")
    blueprint = copy.deepcopy(payload)
    issues: list[str] = []

    _require_slug(blueprint, "name", "설계도 name", issues)
    blueprint.setdefault("title", blueprint.get("name", ""))
    blueprint.setdefault("description", "")
    blueprint["seed"] = _as_int(blueprint.get("seed", 1), "seed", issues)
    start_date = _as_date(blueprint.get("start_date"), "start_date", issues)
    total_days = _as_int(blueprint.get("days"), "days", issues)
    if total_days is not None and not 14 <= total_days <= MAX_DAYS:
        issues.append(f"days는 14~{MAX_DAYS} 사이여야 합니다(지금 {total_days}).")

    tables = blueprint.get("tables")
    if not isinstance(tables, list) or not tables:
        issues.append("tables에 표가 하나 이상 있어야 합니다.")
        tables = []
    table_by_name: dict[str, dict[str, Any]] = {}
    for table_index, table in enumerate(tables):
        label = f"tables[{table_index}]"
        if not isinstance(table, dict):
            issues.append(f"{label}는 객체여야 합니다.")
            continue
        _normalize_table(table, label, issues)
        table_name = table.get("name")
        if isinstance(table_name, str):
            if table_name in table_by_name:
                issues.append(f"표 이름 '{table_name}'이 두 번 나옵니다.")
            table_by_name[table_name] = table
    if not any(table.get("kind") == "fact" for table in table_by_name.values()):
        issues.append("fact 표(날짜별로 행이 생기는 표)가 하나 이상 있어야 합니다.")
    for table in table_by_name.values():
        _check_column_links(table, table_by_name, issues)
    _check_expected_rows(table_by_name, total_days, issues)

    holdout_days = _normalize_forecast(blueprint, table_by_name, total_days, issues)
    events = blueprint.get("events", [])
    if not isinstance(events, list):
        issues.append("events는 목록이어야 합니다.")
        events = []
    blueprint["events"] = events
    event_ids: set[str] = set()
    for event_index, event in enumerate(events):
        _normalize_event(
            event,
            f"events[{event_index}]",
            table_by_name=table_by_name,
            start_date=start_date,
            total_days=total_days,
            holdout_days=holdout_days,
            event_ids=event_ids,
            issues=issues,
        )

    if issues:
        numbered = "\n".join(f"{number}. {issue}" for number, issue in enumerate(issues, start=1))
        raise BlueprintError(f"설계도에 고칠 곳이 {len(issues)}개 있습니다.\n{numbered}", detail=numbered)
    return blueprint


def blueprint_dates(blueprint: dict[str, Any]) -> list[date]:
    """Return every calendar date covered by a normalized blueprint."""
    start_date = date.fromisoformat(blueprint["start_date"])
    return [start_date + timedelta(days=offset) for offset in range(blueprint["days"])]


def column_role(column: dict[str, Any]) -> str:
    """Return the analysis role a column was designed to play (used by the answer key)."""
    return {
        "id": "identifier",
        "ref": "identifier",
        "category": "dimension",
        "number": "measure",
        "text": "text",
    }[column["kind"]]


def _normalize_table(table: dict[str, Any], label: str, issues: list[str]) -> None:
    _require_slug(table, "name", f"{label}.name", issues)
    label = f"표 '{table.get('name', label)}'"
    table.setdefault("title", table.get("name", ""))
    kind = table.get("kind")
    if kind not in TABLE_KINDS:
        issues.append(f"{label}의 kind는 {TABLE_KINDS} 중 하나여야 합니다(지금 {kind!r}).")
    if kind == "dimension":
        rows = _as_int(table.get("rows"), f"{label}.rows", issues)
        if rows is not None and not 1 <= rows <= MAX_DIMENSION_ROWS:
            issues.append(f"{label}.rows는 1~{MAX_DIMENSION_ROWS} 사이여야 합니다.")
    if kind == "fact":
        _normalize_daily(table, label, issues)
        _normalize_date_column(table, label, issues)

    columns = table.get("columns")
    if not isinstance(columns, list) or not columns:
        issues.append(f"{label}에 columns가 하나 이상 있어야 합니다.")
        table["columns"] = []
        return
    _check_hidden_columns(columns, label, issues)
    seen_names: set[str] = set()
    date_name = table.get("date_column", {}).get("name") if isinstance(table.get("date_column"), dict) else None
    if date_name:
        seen_names.add(date_name)
    for column_index, column in enumerate(columns):
        if not isinstance(column, dict):
            issues.append(f"{label}.columns[{column_index}]는 객체여야 합니다.")
            continue
        column_name = column.get("name")
        if not isinstance(column_name, str) or not column_name.strip():
            issues.append(f"{label}.columns[{column_index}]에 name이 없습니다.")
            continue
        if column_name in seen_names:
            issues.append(f"{label}에 열 이름 '{column_name}'이 두 번 나옵니다.")
        seen_names.add(column_name)
        _normalize_column(column, f"{label}의 열 '{column_name}'", issues)


def _normalize_daily(table: dict[str, Any], label: str, issues: list[str]) -> None:
    daily = table.get("daily")
    if not isinstance(daily, dict):
        issues.append(f"{label}은 fact 표라 daily(하루 행 수 설정)가 필요합니다.")
        table["daily"] = {}
        return
    base = _as_float(daily.get("base"), f"{label}.daily.base", issues)
    if base is not None and not 1 <= base <= 20000:
        issues.append(f"{label}.daily.base는 1~20000 사이여야 합니다.")
    factors = daily.setdefault("weekday_factors", [1, 1, 1, 1, 1, 1, 1])
    if not _is_number_list(factors, 7) or any(factor < 0 for factor in factors):
        issues.append(f"{label}.daily.weekday_factors는 월~일 순서의 0 이상 숫자 7개여야 합니다.")
    daily["trend_percent_per_week"] = _as_float(
        daily.get("trend_percent_per_week", 0), f"{label}.daily.trend_percent_per_week", issues
    )
    noise_percent = _as_float(daily.get("noise_percent", 8), f"{label}.daily.noise_percent", issues)
    if noise_percent is not None and not 0 <= noise_percent <= 50:
        issues.append(f"{label}.daily.noise_percent는 0~50 사이여야 합니다.")
    daily["noise_percent"] = noise_percent


def _normalize_date_column(table: dict[str, Any], label: str, issues: list[str]) -> None:
    date_column = table.get("date_column")
    if not isinstance(date_column, dict) or not isinstance(date_column.get("name"), str):
        issues.append(f"{label}은 fact 표라 date_column.name(날짜 열 이름)이 필요합니다.")
        table["date_column"] = {"name": "", "format": "%Y-%m-%d"}
        return
    date_format = date_column.setdefault("format", "%Y-%m-%d")
    try:
        date(2026, 1, 2).strftime(date_format)
    except (ValueError, TypeError):
        issues.append(f"{label}.date_column.format이 올바른 날짜 형식이 아닙니다.")
    hour_weights = date_column.setdefault("hour_weights", DEFAULT_HOUR_WEIGHTS)
    if not _is_number_list(hour_weights, 24) or sum(hour_weights) <= 0:
        issues.append(f"{label}.date_column.hour_weights는 0시~23시 숫자 24개이고 합이 0보다 커야 합니다.")


def _normalize_column(column: dict[str, Any], label: str, issues: list[str]) -> None:
    kind = column.get("kind")
    if kind not in COLUMN_KINDS:
        issues.append(f"{label}의 kind는 {COLUMN_KINDS} 중 하나여야 합니다(지금 {kind!r}).")
        return
    null_percent = _as_float(column.get("null_percent", 0), f"{label}.null_percent", issues)
    if null_percent is not None and not 0 <= null_percent <= 90:
        issues.append(f"{label}.null_percent는 0~90 사이여야 합니다.")
    if kind == "id" and null_percent:
        issues.append(f"{label}는 id 열이라 빈 값을 둘 수 없습니다.")
    column["null_percent"] = null_percent or 0

    if kind == "id":
        column.setdefault("prefix", "")
        column["start"] = _as_int(column.get("start", 1), f"{label}.start", issues)
    elif kind == "category":
        values = column.get("values")
        if not isinstance(values, dict) or not values:
            issues.append(f"{label}에 values(값: 비중)가 필요합니다.")
        elif not all(isinstance(weight, (int, float)) and weight > 0 for weight in values.values()):
            issues.append(f"{label}.values의 비중은 모두 0보다 큰 숫자여야 합니다.")
    elif kind == "number":
        _normalize_number_column(column, label, issues)
    elif kind == "ref":
        if not isinstance(column.get("table"), str) or not isinstance(column.get("column"), str):
            issues.append(f"{label}는 ref 열이라 table과 column(참조할 표와 열)이 필요합니다.")
    elif kind == "text":
        samples = column.get("samples")
        samples_by = column.get("samples_by")
        if "compose" in column:
            if samples is not None or samples_by is not None:
                issues.append(f"{label}는 compose와 samples·samples_by를 함께 쓸 수 없습니다.")
            _normalize_compose(column["compose"], label, issues)
            return
        if samples is None and samples_by is None:
            issues.append(f"{label}는 text 열이라 samples 또는 samples_by가 필요합니다.")
        if samples is not None and not _is_text_list(samples):
            issues.append(f"{label}.samples는 글 목록이어야 합니다.")
        if samples_by is not None:
            if not isinstance(samples_by, dict) or not isinstance(samples_by.get("column"), str):
                issues.append(f"{label}.samples_by에 column(기준 열 이름)이 필요합니다.")
            elif not isinstance(samples_by.get("samples"), dict) or not all(
                _is_text_list(texts) for texts in samples_by["samples"].values()
            ):
                issues.append(f"{label}.samples_by.samples는 {{값: [글 목록]}} 형태여야 합니다.")


def _check_hidden_columns(columns: list[Any], label: str, issues: list[str]) -> None:
    """Check `hidden` flags: booleans only, never on id columns, and only in tables that have an id to join on."""
    dict_columns = [column for column in columns if isinstance(column, dict)]
    hidden_columns = [column for column in dict_columns if "hidden" in column]
    for column in hidden_columns:
        if not isinstance(column["hidden"], bool):
            issues.append(f"{label}의 열 '{column.get('name')}'.hidden은 true 또는 false여야 합니다.")
        elif column["hidden"] and column.get("kind") == "id":
            issues.append(f"{label}의 열 '{column.get('name')}'은 id 열이라 숨길 수 없습니다(정답을 잇는 열입니다).")
    if any(column.get("hidden") is True for column in hidden_columns) and not any(
        column.get("kind") == "id" for column in dict_columns
    ):
        issues.append(f"{label}에 숨긴 열이 있으면 id 열이 하나 있어야 합니다(answer/의 정답과 input/의 행을 잇는 데 씀).")


def _normalize_compose(compose: Any, label: str, issues: list[str]) -> None:
    """Validate a text `compose` spec in place: parts of fixed or column-keyed snippets joined by a separator."""
    if not isinstance(compose, dict) or not isinstance(compose.get("parts"), list) or not compose["parts"]:
        issues.append(f"{label}.compose는 parts(조각 목록)가 하나 이상 있는 객체여야 합니다.")
        return
    if not isinstance(compose.get("separator", " "), str):
        issues.append(f"{label}.compose.separator는 글자여야 합니다.")
    if not isinstance(compose.get("shuffle_middle", False), bool):
        issues.append(f"{label}.compose.shuffle_middle은 true 또는 false여야 합니다.")
    for part_index, part in enumerate(compose["parts"]):
        part_label = f"{label}.compose.parts[{part_index}]"
        if not isinstance(part, dict) or "pick" not in part:
            issues.append(f"{part_label}에 pick(고를 글 목록)이 필요합니다.")
            continue
        percent = part.get("percent", 100)
        if isinstance(percent, bool) or not isinstance(percent, (int, float)) or not 0 < percent <= 100:
            issues.append(f"{part_label}.percent는 0보다 크고 100 이하인 숫자여야 합니다.")
        by_columns = part.get("by")
        if by_columns is None:
            if not _is_text_list(part["pick"]):
                issues.append(f"{part_label}.pick은 글 목록이어야 합니다(by가 없을 때).")
            continue
        if isinstance(by_columns, str):
            part["by"] = by_columns = [by_columns]
        if not isinstance(by_columns, list) or not by_columns or not all(isinstance(name, str) for name in by_columns):
            issues.append(f"{part_label}.by는 기준 열 이름이나 이름 목록이어야 합니다.")
        elif not isinstance(part["pick"], dict) or not part["pick"] or not all(
            _is_text_list(texts) for texts in part["pick"].values()
        ):
            issues.append(f"{part_label}.pick은 {{값: [글 목록]}} 형태여야 합니다(여러 기준 열이면 값을 |로 이음).")


def _compose_key_combinations(by_columns: list[str], column_by_name: dict[Any, dict[str, Any]]) -> list[str] | None:
    """Return every 'a|b' key a compose part must cover, or None when a by-column is not a category."""
    keys = [""]
    for name in by_columns:
        column = column_by_name.get(name, {})
        if column.get("kind") != "category" or not isinstance(column.get("values"), dict):
            return None
        keys = [f"{prefix}|{value}" if prefix else str(value) for prefix in keys for value in column["values"]]
    return keys


def _normalize_number_column(column: dict[str, Any], label: str, issues: list[str]) -> None:
    distribution = column.setdefault("distribution", "normal")
    if distribution not in DISTRIBUTIONS:
        issues.append(f"{label}.distribution은 {DISTRIBUTIONS} 중 하나여야 합니다.")
    mean = _as_float(column.get("mean"), f"{label}.mean", issues)
    sd = _as_float(column.get("sd", 0), f"{label}.sd", issues)
    if mean is not None and distribution == "lognormal" and mean <= 0:
        issues.append(f"{label}는 lognormal이라 mean이 0보다 커야 합니다.")
    if sd is not None and sd < 0:
        issues.append(f"{label}.sd는 0 이상이어야 합니다.")
    column["sd"] = sd
    column["min"] = _as_float(column.get("min", 0), f"{label}.min", issues)
    column["max"] = _as_float(column.get("max", 1e12), f"{label}.max", issues)
    if column["min"] is not None and column["max"] is not None and column["min"] > column["max"]:
        issues.append(f"{label}의 min이 max보다 큽니다.")
    decimals = _as_int(column.get("decimals", 0), f"{label}.decimals", issues)
    if decimals is not None and not 0 <= decimals <= 4:
        issues.append(f"{label}.decimals는 0~4 사이여야 합니다.")
    column["decimals"] = decimals
    factor_by = column.get("factor_by")
    if factor_by is not None and (
        not isinstance(factor_by, dict)
        or not isinstance(factor_by.get("column"), str)
        or not isinstance(factor_by.get("factors"), dict)
    ):
        issues.append(f"{label}.factor_by는 {{column: 열 이름, factors: {{값: 배율}}}} 형태여야 합니다.")


def _check_column_links(
    table: dict[str, Any], table_by_name: dict[str, dict[str, Any]], issues: list[str]
) -> None:
    label = f"표 '{table.get('name')}'"
    earlier_names: set[str] = set()
    column_by_name = {column.get("name"): column for column in table.get("columns", []) if isinstance(column, dict)}
    for column in table.get("columns", []):
        if not isinstance(column, dict):
            continue
        name = column.get("name")
        if column.get("kind") not in COLUMN_KINDS:
            earlier_names.add(name)
            continue
        if column["kind"] == "ref":
            target = table_by_name.get(column.get("table"))
            if target is None:
                issues.append(f"{label}의 열 '{name}'이 없는 표 '{column.get('table')}'를 참조합니다.")
            elif target.get("kind") != "dimension":
                issues.append(f"{label}의 열 '{name}'은 dimension 표만 참조할 수 있습니다.")
            elif target is table:
                issues.append(f"{label}의 열 '{name}'이 자기 표를 참조합니다.")
            elif not any(
                isinstance(target_column, dict) and target_column.get("name") == column.get("column")
                for target_column in target.get("columns", [])
            ):
                issues.append(f"{label}의 열 '{name}'이 참조하는 열 '{column.get('column')}'이 표 '{target.get('name')}'에 없습니다.")
        for link_key in ("factor_by", "samples_by"):
            link = column.get(link_key)
            if isinstance(link, dict) and isinstance(link.get("column"), str):
                linked_name = link["column"]
                if linked_name not in column_by_name:
                    issues.append(f"{label}의 열 '{name}'의 {link_key}가 없는 열 '{linked_name}'을 가리킵니다.")
                elif linked_name not in earlier_names:
                    issues.append(f"{label}의 열 '{name}'의 {link_key} 기준 열 '{linked_name}'은 이 열보다 앞에 있어야 합니다.")
        compose = column.get("compose")
        if isinstance(compose, dict) and isinstance(compose.get("parts"), list):
            _check_compose_links(compose["parts"], f"{label}의 열 '{name}'", column_by_name, earlier_names, issues)
        earlier_names.add(name)


def _check_compose_links(
    parts: list[Any],
    label: str,
    column_by_name: dict[Any, dict[str, Any]],
    earlier_names: set[Any],
    issues: list[str],
) -> None:
    for part_index, part in enumerate(parts):
        if not isinstance(part, dict) or not isinstance(part.get("by"), list) or not isinstance(part.get("pick"), dict):
            continue
        by_columns = part["by"]
        missing = [name for name in by_columns if name not in column_by_name]
        late = [name for name in by_columns if name in column_by_name and name not in earlier_names]
        if missing:
            issues.append(f"{label}의 compose.parts[{part_index}].by가 없는 열 {missing}을 가리킵니다.")
        if late:
            issues.append(f"{label}의 compose.parts[{part_index}].by 기준 열 {late}은 이 열보다 앞에 있어야 합니다.")
        if missing or late:
            continue
        required_keys = _compose_key_combinations(by_columns, column_by_name)
        if required_keys is not None:
            absent = [key for key in required_keys if key not in part["pick"]]
            if absent:
                issues.append(f"{label}의 compose.parts[{part_index}].pick에 값 조합 {absent[:5]}의 글이 없습니다.")


def _check_expected_rows(
    table_by_name: dict[str, dict[str, Any]], total_days: int | None, issues: list[str]
) -> None:
    if total_days is None:
        return
    for table in table_by_name.values():
        daily = table.get("daily") or {}
        base = daily.get("base")
        if table.get("kind") == "fact" and isinstance(base, (int, float)) and base * total_days > MAX_EXPECTED_ROWS:
            issues.append(
                f"표 '{table.get('name')}'의 예상 행 수가 {int(base * total_days):,}행으로 상한 {MAX_EXPECTED_ROWS:,}행을 넘습니다."
            )


def _normalize_forecast(
    blueprint: dict[str, Any],
    table_by_name: dict[str, dict[str, Any]],
    total_days: int | None,
    issues: list[str],
) -> int:
    forecast = blueprint.get("forecast")
    if forecast is None:
        blueprint["forecast"] = None
        return 0
    if not isinstance(forecast, dict):
        issues.append("forecast는 {table, holdout_days} 객체이거나 null이어야 합니다.")
        return 0
    target = table_by_name.get(forecast.get("table"))
    if target is None or target.get("kind") != "fact":
        issues.append(f"forecast.table '{forecast.get('table')}'은 fact 표여야 합니다.")
    holdout_days = _as_int(forecast.get("holdout_days", 14), "forecast.holdout_days", issues) or 0
    if total_days is not None and not 7 <= holdout_days <= total_days // 3:
        issues.append(f"forecast.holdout_days는 7 이상, 전체 기간의 1/3 이하여야 합니다(지금 {holdout_days}).")
    forecast["holdout_days"] = holdout_days
    return holdout_days


def _normalize_event(
    event: Any,
    label: str,
    *,
    table_by_name: dict[str, dict[str, Any]],
    start_date: date | None,
    total_days: int | None,
    holdout_days: int,
    event_ids: set[str],
    issues: list[str],
) -> None:
    if not isinstance(event, dict):
        issues.append(f"{label}는 객체여야 합니다.")
        return
    event_id = event.get("id")
    if not isinstance(event_id, str) or not event_id:
        issues.append(f"{label}에 id가 필요합니다.")
    elif event_id in event_ids:
        issues.append(f"사건 id '{event_id}'가 두 번 나옵니다.")
    else:
        event_ids.add(event_id)
        label = f"사건 '{event_id}'"
    event.setdefault("title", event_id or "")
    kind = event.get("kind")
    if kind not in EVENT_KINDS:
        issues.append(f"{label}의 kind는 {EVENT_KINDS} 중 하나여야 합니다(지금 {kind!r}).")
    table = table_by_name.get(event.get("table"))
    if table is None or table.get("kind") != "fact":
        issues.append(f"{label}의 table '{event.get('table')}'은 fact 표여야 합니다.")
        table = None

    event_start = _as_date(event.get("start"), f"{label}.start", issues)
    event_days = _as_int(event.get("days", 1), f"{label}.days", issues)
    if start_date and total_days and event_start and event_days:
        first_offset = (event_start - start_date).days
        last_allowed = total_days - holdout_days
        if first_offset < 7 or first_offset + event_days > last_allowed:
            end_date = start_date + timedelta(days=last_allowed - 1)
            issues.append(
                f"{label}의 기간은 시작 7일 뒤부터 {end_date.isoformat()} 안에 있어야 합니다"
                "(예측 검증 구간과 겹치면 안 됩니다)."
            )
        if event_days < 1:
            issues.append(f"{label}.days는 1 이상이어야 합니다.")

    filters = event.setdefault("filter", {})
    column_by_name = {}
    if table is not None:
        column_by_name = {column.get("name"): column for column in table.get("columns", []) if isinstance(column, dict)}
    if not isinstance(filters, dict):
        issues.append(f"{label}.filter는 {{열 이름: 값}} 객체여야 합니다.")
    elif table is not None:
        for filter_name, filter_value in filters.items():
            column = column_by_name.get(filter_name)
            if column is None:
                issues.append(f"{label}.filter의 열 '{filter_name}'이 표에 없습니다.")
            elif column.get("kind") == "category" and str(filter_value) not in map(str, column.get("values", {})):
                issues.append(f"{label}.filter의 '{filter_name}' 값 '{filter_value}'이 values에 없습니다.")
            elif column.get("kind") not in ("category", "ref"):
                issues.append(f"{label}.filter에는 category·ref 열만 쓸 수 있습니다('{filter_name}').")

    if kind in ("volume", "metric"):
        factor = _as_float(event.get("factor"), f"{label}.factor", issues)
        if factor is not None and not 0.05 <= factor <= 20:
            issues.append(f"{label}.factor는 0.05~20 사이여야 합니다.")
        if factor is not None and abs(factor - 1) < 0.2:
            issues.append(f"{label}.factor가 1에 너무 가깝습니다(0.8 미만 또는 1.2 초과로). 찾을 수 없는 사건이 됩니다.")
    if kind == "metric":
        metric_column = column_by_name.get(event.get("column"))
        if table is not None and (metric_column is None or metric_column.get("kind") != "number"):
            issues.append(f"{label}.column '{event.get('column')}'은 같은 표의 number 열이어야 합니다.")
    if kind == "drop":
        percent = _as_float(event.get("percent", 100), f"{label}.percent", issues)
        if percent is not None and not 30 <= percent <= 100:
            issues.append(f"{label}.percent는 30~100 사이여야 합니다.")
        event["percent"] = percent


def _require_slug(payload: dict[str, Any], key: str, label: str, issues: list[str]) -> None:
    value = payload.get(key)
    if not isinstance(value, str) or not SLUG_PATTERN.fullmatch(value):
        issues.append(f"{label}은 영어 소문자로 시작하는 영문·숫자·밑줄 40자 이내여야 합니다(지금 {value!r}).")


def _as_int(value: Any, label: str, issues: list[str]) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value:
        issues.append(f"{label}는 정수여야 합니다(지금 {value!r}).")
        return None
    return int(value)


def _as_float(value: Any, label: str, issues: list[str]) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        issues.append(f"{label}는 숫자여야 합니다(지금 {value!r}).")
        return None
    return float(value)


def _as_date(value: Any, label: str, issues: list[str]) -> date | None:
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        issues.append(f"{label}는 YYYY-MM-DD 날짜여야 합니다(지금 {value!r}).")
        return None


def _is_number_list(values: Any, length: int) -> bool:
    return (
        isinstance(values, list)
        and len(values) == length
        and all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values)
    )


def _is_text_list(values: Any) -> bool:
    return isinstance(values, list) and bool(values) and all(isinstance(value, str) for value in values)
