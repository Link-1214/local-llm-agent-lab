"""
Local LLM Lab - 0단계 속도 측정

역할:
- 모델 × 스레드 수마다 서버를 켜고, 세 가지 요청의 시간과 속도를 잰다.
  1. short: 짧은 질문에 한국어 답 (답 쓰는 속도)
  2. roles: 실제 데이터(cs_tickets) 열 요약을 주고 열 역할을 JSON으로 받기 (입력 처리 속도, 정답률)
  3. roles_again: 같은 요청을 한 번 더 (입력 재사용 효과)
- 결과는 runs/bench_<시각>.json 에 남기고 표로 출력한다.

쓰는 법: `python tools/bench_speed.py --threads 0 4` (0 = 서버 기본값, 모든 코어)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from llm_lab.core.llm import LlamaServer, LocalLLM, list_models  # noqa: E402
from llm_lab.errors import LabError  # noqa: E402

DATASET_DIR = PROJECT_ROOT / "data" / "cs_tickets"
ROLE_CHOICES = ["date", "identifier", "dimension", "measure", "text"]
ROLE_SCHEMA = {
    "type": "object",
    "properties": {
        "columns": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "role": {"type": "string", "enum": ROLE_CHOICES},
                    "reason": {"type": "string", "maxLength": 60},
                },
                "required": ["name", "role", "reason"],
            },
        }
    },
    "required": ["columns"],
}


def main() -> int:
    """Run the speed benchmark and print a summary table."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, nargs="+", default=[0])
    parser.add_argument("--models", nargs="*", default=None, help="파일 이름 일부로 거르기")
    arguments = parser.parse_args()

    profile_text, truth = _profile_tickets()
    models = [path for path in list_models() if not arguments.models or any(key in path.name for key in arguments.models)]
    results: list[dict[str, Any]] = []
    for model_path in models:
        for threads in arguments.threads:
            label = f"{model_path.stem} / threads={threads or 'auto'}"
            print(f"== {label}", flush=True)
            try:
                results.append(_bench_one(model_path, threads or None, profile_text, truth))
            except LabError as error:
                print(f"   실패: {error.user_message} ({error.detail})", flush=True)
                results.append({"model": model_path.stem, "threads": threads or "auto", "error": error.user_message})

    out_dir = PROJECT_ROOT / "runs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"bench_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n결과 파일: {out_path}")
    return 0


def _bench_one(model_path: Path, threads: int | None, profile_text: str, truth: dict[str, str]) -> dict[str, Any]:
    log_path = PROJECT_ROOT / "runs" / f"server_{model_path.stem}_{threads or 'auto'}.log"
    log_path.parent.mkdir(exist_ok=True)
    record: dict[str, Any] = {"model": model_path.stem, "threads": threads or "auto"}
    with LlamaServer(model_path, threads=threads, log_path=log_path) as server:
        record["load_seconds"] = round(server.load_seconds, 1)
        client = LocalLLM(server.base_url)

        short = client.chat(
            [{"role": "user", "content": "로컬 LLM이 무엇인지 한국어 두 문장으로 설명해 주세요."}],
            max_tokens=160,
        )
        record["short"] = _timing_record(short)
        record["short"]["text"] = short.text.strip()
        print(f"   short: {short.timings.wall_seconds}s, 생성 {short.timings.predicted_per_second:.1f} tok/s", flush=True)

        messages = [
            {"role": "system", "content": _ROLE_SYSTEM_PROMPT},
            {"role": "user", "content": profile_text},
        ]
        for case_name in ("roles", "roles_again"):
            reply = client.chat(messages, schema=ROLE_SCHEMA, max_tokens=700)
            predicted = {item["name"]: item["role"] for item in reply.data.get("columns", [])}
            correct = sum(1 for name, role in truth.items() if predicted.get(name) == role)
            record[case_name] = _timing_record(reply)
            record[case_name].update({"correct": correct, "total": len(truth), "predicted": predicted})
            print(
                f"   {case_name}: {reply.timings.wall_seconds}s, 입력 {reply.timings.prompt_tokens}tok "
                f"({reply.timings.prompt_per_second:.0f} tok/s, 재사용 {reply.timings.cached_tokens}), "
                f"생성 {reply.timings.predicted_per_second:.1f} tok/s, 정답 {correct}/{len(truth)}",
                flush=True,
            )
    return record


def _timing_record(reply: Any) -> dict[str, Any]:
    timings = reply.timings
    return {
        "wall_seconds": timings.wall_seconds,
        "prompt_tokens": timings.prompt_tokens,
        "prompt_per_second": round(timings.prompt_per_second, 1),
        "cached_tokens": timings.cached_tokens,
        "predicted_tokens": timings.predicted_tokens,
        "predicted_per_second": round(timings.predicted_per_second, 1),
        "finish_reason": reply.finish_reason,
    }


def _profile_tickets() -> tuple[str, dict[str, str]]:
    """Return a compact column profile of the cs_tickets input and the true roles."""
    csv_path = DATASET_DIR / "input" / "tickets.csv"
    if not csv_path.exists():
        raise SystemExit("data/cs_tickets가 없습니다. 먼저 `python -m llm_lab.datagen make blueprints/cs_tickets.json`")
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [row for _, row in zip(range(3000), reader)]
    lines = [f"표 이름: tickets (총 {len(rows)}행 표본)", "열 요약:"]
    for name in rows[0]:
        values = [row[name] for row in rows]
        filled = [value for value in values if value != ""]
        distinct = len(set(filled))
        examples = ", ".join(list(dict.fromkeys(filled))[:5])
        lines.append(f"- {name}: 빈 값 {len(values) - len(filled)}개, 서로 다른 값 {distinct}개, 예시: {examples}")
    answer_key = json.loads((DATASET_DIR / "answer" / "answer_key.json").read_text(encoding="utf-8"))
    truth = {column["name"]: column["role"] for column in answer_key["tables"]["tickets"]["columns"]}
    return "\n".join(lines), truth


_ROLE_SYSTEM_PROMPT = """당신은 데이터 분석가입니다. 표의 열 요약을 보고 각 열의 역할을 하나씩 고르세요.
역할:
- date: 날짜나 시각
- identifier: 행이나 대상을 구분하는 번호·코드. 숫자여도 더하거나 평균 내면 안 되는 값
- dimension: 묶어서 볼 범주(채널, 유형, 지역 등)
- measure: 더하거나 평균 낼 수 있는 수치
- text: 자유로운 글
모든 열에 대해 name, role, reason(30자 이내 한국어)을 JSON으로 답하세요."""


if __name__ == "__main__":
    sys.exit(main())
