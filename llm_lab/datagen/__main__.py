"""
Local LLM Lab - 데이터 공장 명령줄

쓰는 법 (10_Local_LLM_Agent 폴더에서):
- `python -m llm_lab.datagen list`                       기본 설계도 목록
- `python -m llm_lab.datagen check blueprints/cs_tickets.json`   설계도만 검사
- `python -m llm_lab.datagen make blueprints/cs_tickets.json`    data/<이름>/에 생성
  옵션: `--out <폴더>`, `--seed <정수>`
- `python -m llm_lab.datagen draft "물류센터 일별 출고 데이터" --model 4B [--make]`
  로컬 LLM이 새 설계도 초안을 써서 blueprints/drafts/에 저장(--make면 data/draft_<이름>/에 생성까지)
- `python -m llm_lab.datagen rowdemo --model 2B [--rows 50] [--blueprint blueprints/cs_tickets.json]`
  LLM이 CSV 행을 직접 쓰는 비교 시연. 보고서는 실행 폴더의 report.md

LLM 명령 공통 옵션: `--port`(기본 8091), `--threads`, `--attempts`(draft 단계별 상한, 기본 3).
LLM 명령은 runs/<시각>_datagen_<draft|rowdemo-...>_<모델>/에 log.jsonl, result.json, server.log를 남긴다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from llm_lab.core.agent import RunLog, write_json
from llm_lab.core.llm import DEFAULT_PORT, LlamaServer, LocalLLM, find_model
from llm_lab.datagen import llm_writer, row_demo
from llm_lab.datagen.blueprint import normalize_blueprint
from llm_lab.datagen.checks import measure_events
from llm_lab.datagen.generator import generate_dataset
from llm_lab.datagen.writer import write_dataset
from llm_lab.errors import LabError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BLUEPRINT_DIR = PROJECT_ROOT / "blueprints"
DRAFTS_DIR = BLUEPRINT_DIR / "drafts"
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_ROW_DEMO_BLUEPRINT = BLUEPRINT_DIR / "cs_tickets.json"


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
    draft_parser = commands.add_parser("draft", help="로컬 LLM이 주제로 새 설계도 초안 쓰기")
    draft_parser.add_argument("topic", help='한 줄 주제, 예: "물류센터 일별 출고 데이터"')
    draft_parser.add_argument("--make", action="store_true", help="초안이 통과하면 데이터까지 생성")
    draft_parser.add_argument("--attempts", type=int, default=3, help="단계별 수정 횟수 상한")
    rowdemo_parser = commands.add_parser("rowdemo", help="LLM이 CSV 행을 직접 쓰는 비교 시연")
    rowdemo_parser.add_argument("--rows", type=int, default=50)
    rowdemo_parser.add_argument("--blueprint", type=Path, default=DEFAULT_ROW_DEMO_BLUEPRINT)
    for llm_parser in (draft_parser, rowdemo_parser):
        llm_parser.add_argument("--model", default="4B", help="runtime/models 파일 이름 일부(2B, 4B)")
        llm_parser.add_argument("--port", type=int, default=DEFAULT_PORT)
        llm_parser.add_argument("--threads", type=int, default=None)
    arguments = parser.parse_args(argv)

    try:
        if arguments.command == "list":
            return _list_blueprints()
        if arguments.command == "draft":
            return _draft(arguments)
        if arguments.command == "rowdemo":
            return _row_demo(arguments)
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


def _draft(arguments: argparse.Namespace) -> int:
    model_path = find_model(arguments.model)
    log = RunLog("datagen", "draft", model_path.name)
    print(f"주제 '{arguments.topic}' → {model_path.name}로 설계도 초안 작성 (기록: {log.dir})")
    result_payload: dict[str, Any] = {"command": "draft", "topic": arguments.topic, "model": model_path.name, "success": False}
    try:
        with LlamaServer(
            model_path, port=arguments.port, threads=arguments.threads, log_path=log.dir / "server.log"
        ) as server:
            log.record("server_ready", load_seconds=round(server.load_seconds, 1))
            result_payload["server_load_seconds"] = round(server.load_seconds, 1)
            draft = llm_writer.write_blueprint_draft(
                LocalLLM(server.base_url), arguments.topic, log=log, max_attempts=arguments.attempts,
                description=f"로컬 LLM({model_path.name}) 초안. 주제: {arguments.topic}",
            )
    except LabError as error:
        log.record("error", error=error.user_message, detail=error.detail)
        result_payload.update(error=error.user_message, **log.summary())
        write_json(log.dir / "result.json", result_payload)
        raise

    draft_path = llm_writer.save_draft(draft, DRAFTS_DIR)
    write_json(log.dir / "blueprint_draft.json", draft.blueprint)
    print(llm_writer.describe_result(draft))
    print(f"초안 저장: {draft_path}")
    result_payload.update(llm_writer.draft_result_payload(draft))
    result_payload["draft_path"] = str(draft_path.relative_to(PROJECT_ROOT))
    exit_code = 0 if draft.success else 1
    if arguments.make and draft.success:
        data_dir = DATA_DIR / f"draft_{draft.name}"
        exit_code = _make(draft.blueprint, out_dir=data_dir, seed=None)
        result_payload["data_dir"] = str(data_dir.relative_to(PROJECT_ROOT))
    elif arguments.make:
        print("초안이 검사를 통과하지 못해 데이터는 만들지 않았습니다.")
    result_payload.update(log.summary())
    write_json(log.dir / "result.json", result_payload)
    print(f"LLM {log.llm_calls}회, LLM 시간 {log.llm_seconds:.1f}초, 답 토큰 {log.predicted_tokens:,}개 → {log.dir / 'result.json'}")
    return exit_code


def _row_demo(arguments: argparse.Namespace) -> int:
    payload = _read_blueprint(arguments.blueprint)
    model_path = find_model(arguments.model)
    log = RunLog("datagen", f"rowdemo-{payload.get('name', 'blueprint')}", model_path.name)
    print(f"{model_path.name}에게 {arguments.rows}행을 직접 쓰게 합니다 (기록: {log.dir})")
    result_payload: dict[str, Any] = {"command": "rowdemo", "model": model_path.name, "success": False}
    try:
        with LlamaServer(
            model_path, port=arguments.port, threads=arguments.threads, log_path=log.dir / "server.log"
        ) as server:
            log.record("server_ready", load_seconds=round(server.load_seconds, 1))
            result_payload["server_load_seconds"] = round(server.load_seconds, 1)
            demo = row_demo.run_row_demo(LocalLLM(server.base_url), payload, log=log, row_count=arguments.rows)
    except LabError as error:
        log.record("error", error=error.user_message, detail=error.detail)
        result_payload.update(error=error.user_message, **log.summary())
        write_json(log.dir / "result.json", result_payload)
        raise

    extrapolation = row_demo.extrapolate(demo)
    report_text = row_demo.format_report(demo, model_name=model_path.name, extrapolation=extrapolation)
    (log.dir / "rows_written.csv").write_text(demo.raw_text, encoding="utf-8-sig")
    (log.dir / "report.md").write_text(report_text, encoding="utf-8")
    result_payload.update(row_demo.result_payload(demo, extrapolation=extrapolation))
    result_payload.update(log.summary())
    write_json(log.dir / "result.json", result_payload)
    print(report_text)
    print(f"보고서: {log.dir / 'report.md'}")
    return 0 if result_payload["success"] else 1


def _read_blueprint(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise LabError(f"설계도 파일을 읽을 수 없습니다: {path}", detail=str(error)) from error
    except json.JSONDecodeError as error:
        raise LabError(f"설계도가 올바른 JSON이 아닙니다: {path} ({error.lineno}행)", detail=str(error)) from error


if __name__ == "__main__":
    sys.exit(main())
