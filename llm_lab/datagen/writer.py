"""
Local LLM Lab - Dataset Writer

역할:
- 만들어진 표를 폴더에 쓴다. 앱에 줄 것과 채점용 정답을 폴더로 나눈다(D-003, D-007).

출력 폴더:
- `input/<표>.csv`: 앱에 주는 원천 데이터. 엑셀에서 한글이 깨지지 않게 UTF-8 BOM으로 쓴다.
- `answer/answer_key.json`: 열 역할 정답, 숨긴 사건과 실측 효과, 예측 구간 일별 건수.
- `answer/blueprint.json`: 정규화된 설계도(숨긴 사건이 들어 있으므로 앱에 주지 않는다).
- `answer/holdout_<표>.csv`: 예측 검증 구간의 실제 행.
- `manifest.json`: 파일별 행 수와 SHA-256. 같은 seed로 다시 만들면 해시가 같아야 한다.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from llm_lab.datagen.blueprint import column_role
from llm_lab.datagen.generator import INTERNAL_TIMESTAMP_KEY, GeneratedDataset, GeneratedTable, holdout_start_date

CSV_ENCODING = "utf-8-sig"


def write_dataset(dataset: GeneratedDataset, out_dir: Path, *, measurements: list[dict[str, Any]]) -> dict[str, Any]:
    """Write input CSVs, the answer folder and a manifest; return the manifest."""
    input_dir = out_dir / "input"
    answer_dir = out_dir / "answer"
    input_dir.mkdir(parents=True, exist_ok=True)
    answer_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for table in dataset.tables.values():
        written.append(_write_csv(input_dir / f"{table.name}.csv", table, table.rows))
        if table.holdout_rows:
            written.append(_write_csv(answer_dir / f"holdout_{table.name}.csv", table, table.holdout_rows))

    answer_key = build_answer_key(dataset, measurements=measurements)
    written.append(_write_json(answer_dir / "answer_key.json", answer_key))
    written.append(_write_json(answer_dir / "blueprint.json", dataset.blueprint))

    manifest = {
        "name": dataset.blueprint["name"],
        "seed": dataset.blueprint["seed"],
        "files": [
            {"path": path.relative_to(out_dir).as_posix(), "sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in written
        ],
        "rows": {table.name: len(table.rows) for table in dataset.tables.values()},
        "holdout_rows": {table.name: len(table.holdout_rows) for table in dataset.tables.values() if table.holdout_rows},
    }
    _write_json(out_dir / "manifest.json", manifest)
    return manifest


def build_answer_key(dataset: GeneratedDataset, *, measurements: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the scoring answer key: column roles, planted events and forecast truth."""
    blueprint = dataset.blueprint
    tables_payload = {}
    for table in blueprint["tables"]:
        columns = []
        if table["kind"] == "fact":
            columns.append({"name": table["date_column"]["name"], "role": "date", "kind": "date"})
        columns.extend(
            {"name": column["name"], "role": column_role(column), "kind": column["kind"]} for column in table["columns"]
        )
        tables_payload[table["name"]] = {
            "title": table["title"],
            "kind": table["kind"],
            "rows": len(dataset.tables[table["name"]].rows),
            "columns": columns,
        }

    forecast_payload = None
    forecast = blueprint.get("forecast")
    if forecast:
        target = dataset.tables[forecast["table"]]
        daily_counts = Counter(row[INTERNAL_TIMESTAMP_KEY].date() for row in target.holdout_rows)
        forecast_payload = {
            "table": forecast["table"],
            "holdout_start": holdout_start_date(blueprint).isoformat(),
            "holdout_days": forecast["holdout_days"],
            "daily_rows": [{"date": day.isoformat(), "rows": daily_counts[day]} for day in sorted(daily_counts)],
            "holdout_file": f"answer/holdout_{forecast['table']}.csv",
        }

    return {
        "name": blueprint["name"],
        "title": blueprint["title"],
        "seed": blueprint["seed"],
        "tables": tables_payload,
        "events": measurements,
        "forecast": forecast_payload,
    }


def _write_csv(path: Path, table: GeneratedTable, rows: list[dict[str, Any]]) -> Path:
    with path.open("w", encoding=CSV_ENCODING, newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(table.column_names)
        for row in rows:
            writer.writerow(["" if row.get(name) is None else row[name] for name in table.column_names])
    return path


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
