"""
Local LLM Lab - 데이터 공장 명령줄

쓰는 법 (10_Local_LLM_Agent 폴더에서):
- `python -m llm_lab.datagen list`                       기본 설계도 목록
- `python -m llm_lab.datagen check blueprints/cs_tickets.json`   설계도만 검사
- `python -m llm_lab.datagen make blueprints/cs_tickets.json`    data/<이름>/에 생성
  옵션: `--out <폴더>`, `--seed <정수>`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from llm_lab.datagen.blueprint import normalize_blueprint
from llm_lab.datagen.checks import measure_events
from llm_lab.datagen.generator import generate_dataset
from llm_lab.datagen.writer import write_dataset
from llm_lab.errors import LabError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BLUEPRINT_DIR = PROJECT_ROOT / "blueprints"
DATA_DIR = PROJECT_ROOT / "data"


def main(argv: list[str] | None = None) -> int:
    """Run the data factory command line and return a process exit code."""
    parser = argparse.ArgumentParser(prog="python -m llm_lab.datagen", description="설계도에서 합성 데이터를 만듭니다.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="기본 설계도 목록")
    check_parser = commands.add_parser("check", help="설계도 검사")
    check_parser.add_argument("blueprint", type=Path)
    make_parser = commands.add_parser("make", help="데이터 생성")
    make_parser.add_argument("blueprint", type=Path)
    make_parser.add_argument("--out", type=Path, default=None)
    make_parser.add_argument("--seed", type=int, default=None)
    arguments = parser.parse_args(argv)

    try:
        if arguments.command == "list":
            return _list_blueprints()
        payload = _read_blueprint(arguments.blueprint)
        if arguments.command == "check":
            blueprint = normalize_blueprint(payload)
            print(f"설계도 '{blueprint['name']}' 검사 통과: 표 {len(blueprint['tables'])}개, 숨긴 사건 {len(blueprint['events'])}개")
            return 0
        return _make(payload, out_dir=arguments.out, seed=arguments.seed)
    except LabError as error:
        print(error.user_message, file=sys.stderr)
        return 2


def _list_blueprints() -> int:
    for path in sorted(BLUEPRINT_DIR.glob("*.json")):
        payload = _read_blueprint(path)
        print(f"{path.name:<24} {payload.get('title', '')}")
    return 0


def _make(payload: dict[str, Any], *, out_dir: Path | None, seed: int | None) -> int:
    started = time.perf_counter()
    dataset = generate_dataset(payload, seed=seed)
    measurements = measure_events(dataset)
    target_dir = out_dir or DATA_DIR / dataset.blueprint["name"]
    manifest = write_dataset(dataset, target_dir, measurements=measurements)
    elapsed = time.perf_counter() - started

    print(f"'{dataset.blueprint['title']}' 생성 완료 ({elapsed:.1f}초, seed {dataset.blueprint['seed']}) → {target_dir}")
    for table_name, row_count in manifest["rows"].items():
        holdout = manifest["holdout_rows"].get(table_name)
        suffix = f" (+ 예측 검증용 {holdout:,}행은 answer/에)" if holdout else ""
        print(f"  input/{table_name}.csv  {row_count:,}행{suffix}")
    for measurement in measurements:
        mark = "보임" if measurement["detectable"] else "안 보임"
        print(
            f"  사건 {measurement['id']} [{measurement['kind']}] {measurement['title']}: "
            f"기대 x{measurement['expected_ratio']}, 실측 x{measurement['measured_ratio']} → {mark}"
        )
    return 0 if all(measurement["detectable"] for measurement in measurements) else 1


def _read_blueprint(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise LabError(f"설계도 파일을 읽을 수 없습니다: {path}", detail=str(error)) from error
    except json.JSONDecodeError as error:
        raise LabError(f"설계도가 올바른 JSON이 아닙니다: {path} ({error.lineno}행)", detail=str(error)) from error


if __name__ == "__main__":
    sys.exit(main())
