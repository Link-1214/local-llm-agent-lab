"""
Dashboard - Column Roles

역할:
- LLM이 열마다 역할(date/identifier/dimension/measure/text)을 고르게 한다.
- 답은 `{"표.열": "역할"}` 한 줄짜리 JSON이다. 이유(reason)는 받지 않는다(답 토큰이 곧 시간, 00_speed.md).
- 코드가 객관적으로 확인할 수 있는 것만 검사해 돌려준다:
  date인데 날짜로 안 읽힘, measure인데 숫자가 아님, 날짜 열이 있는 큰 표에 date가 하나도 없음.
- LLM이 끝내 못 맞히면 코드 규칙(기본값)으로 역할을 정한다.

주의:
- "숫자인데 identifier"(예: 상담원ID, 주문번호)는 코드가 판정하지 않는다. 이것이 LLM이 판단할 몫이고 채점 대상이다.
"""

from __future__ import annotations

from typing import Any

from llm_lab.core.table import Table, date_column_candidates

ROLE_CHOICES = ("date", "identifier", "dimension", "measure", "text")
ID_NAME_HINTS = ("id", "ID", "번호", "코드", "code", "no")

ROLE_RULES = """열 역할:
- date: 날짜나 시각
- identifier: 행이나 대상을 구분하는 번호·코드. 숫자여도 더하거나 평균 내면 안 되는 값
- dimension: 묶어서 볼 범주(채널, 유형, 지역 등)
- measure: 더하거나 평균 낼 수 있는 수치
- text: 자유로운 글"""


def column_keys(tables: dict[str, Table]) -> list[str]:
    """Return "table.column" keys for every column of every table."""
    return [f"{table.name}.{column_name}" for table in tables.values() for column_name in table.columns]


def role_schema(tables: dict[str, Table]) -> dict[str, Any]:
    """Return a JSON schema that forces exactly one role per "table.column" key."""
    keys = column_keys(tables)
    return {
        "type": "object",
        "properties": {key: {"type": "string", "enum": list(ROLE_CHOICES)} for key in keys},
        "required": keys,
        "additionalProperties": False,
    }


def role_task_text() -> str:
    """Return the user instruction for the role step."""
    return "위 표들의 모든 열에 역할을 하나씩 고르세요. 키는 \"표.열\", 값은 역할 이름만 쓰세요."


def validate_roles(data: Any, tables: dict[str, Table]) -> list[str]:
    """Return Korean issues for a role answer that code can check objectively."""
    if not isinstance(data, dict):
        return ["JSON 객체로 답하세요."]
    issues: list[str] = []
    for key in column_keys(tables):
        if data.get(key) not in ROLE_CHOICES:
            issues.append(f"'{key}'의 역할이 없거나 잘못됐습니다. {', '.join(ROLE_CHOICES)} 중 하나를 쓰세요.")
    for table in tables.values():
        date_candidates = set(date_column_candidates(table))
        for column_name in table.columns:
            role = data.get(f"{table.name}.{column_name}")
            if role == "date" and column_name not in date_candidates:
                issues.append(f"'{table.name}.{column_name}'은 값이 날짜로 읽히지 않아 date가 될 수 없습니다.")
            if role == "measure" and not _is_numeric_column(table, column_name):
                issues.append(f"'{table.name}.{column_name}'은 숫자가 아닌 값이 있어 measure가 될 수 없습니다.")
        has_date_role = any(data.get(f"{table.name}.{column_name}") == "date" for column_name in table.columns)
        if table is fact_table(tables) and date_candidates and not has_date_role:
            issues.append(
                f"표 '{table.name}'에 date 열이 없습니다. 날짜로 읽히는 열: {', '.join(sorted(date_candidates))}. 다시 확인하세요."
            )
    return issues


def default_roles(tables: dict[str, Table]) -> dict[str, str]:
    """Return code-rule roles used when the LLM gives up (marked as fallback)."""
    roles: dict[str, str] = {}
    for table in tables.values():
        date_candidates = set(date_column_candidates(table))
        for column_name in table.columns:
            values = [row[column_name] for row in table.rows if row[column_name] is not None]
            distinct = len(set(values))
            id_like_name = any(hint in column_name for hint in ID_NAME_HINTS)
            if column_name in date_candidates and not (values and isinstance(values[0], int) and id_like_name):
                role = "date"
            elif id_like_name or (values and distinct == len(values) and len(values) > 50):
                role = "identifier"
            elif _is_numeric_column(table, column_name):
                role = "measure"
            elif distinct <= 50:
                role = "dimension"
            else:
                role = "text"
            roles[f"{table.name}.{column_name}"] = role
    return roles


def salvage_roles(data: Any, tables: dict[str, Table]) -> dict[str, tuple[str, str]]:
    """Keep each LLM role that passes the per-column checks; use the code rule elsewhere. Return key -> (role, source)."""
    defaults = default_roles(tables)
    answer = data if isinstance(data, dict) else {}
    result: dict[str, tuple[str, str]] = {}
    for table in tables.values():
        date_candidates = set(date_column_candidates(table))
        for column_name in table.columns:
            key = f"{table.name}.{column_name}"
            role = answer.get(key)
            column_ok = (
                role in ROLE_CHOICES
                and not (role == "date" and column_name not in date_candidates)
                and not (role == "measure" and not _is_numeric_column(table, column_name))
            )
            result[key] = (role, "llm") if column_ok else (defaults[key], "default")
        has_date_role = any(result[f"{table.name}.{name}"][0] == "date" for name in table.columns)
        if table is fact_table(tables) and not has_date_role:
            for column_name in table.columns:
                key = f"{table.name}.{column_name}"
                if defaults[key] == "date":
                    result[key] = ("date", "default")
    return result


def fact_table(tables: dict[str, Table]) -> Table:
    """Return the table with the most rows (the one the dashboard is about)."""
    return max(tables.values(), key=lambda table: len(table.rows))


def role_of(column_ref: str, table_name: str, roles: dict[str, str]) -> str | None:
    """Return the role of a query column ("col" in table_name or "other.col")."""
    if f"{table_name}.{column_ref}" in roles:
        return roles[f"{table_name}.{column_ref}"]
    return roles.get(column_ref)


def _is_numeric_column(table: Table, column_name: str) -> bool:
    values = [row[column_name] for row in table.rows[:2000] if row[column_name] is not None]
    return bool(values) and all(isinstance(value, (int, float)) for value in values)
