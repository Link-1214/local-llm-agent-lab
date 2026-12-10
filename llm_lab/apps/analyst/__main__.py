"""
Local LLM Lab - Analyst CLI

쓰는 법 (`10_Local_LLM_Agent` 폴더에서):
    python -m llm_lab.apps.analyst --data data/cs_tickets
    python -m llm_lab.apps.analyst --data data/easy_sales --model 2B --max-steps 6 --help-level 0
    python -m llm_lab.apps.analyst.score runs/<실행 폴더> data/cs_tickets     # 채점(정답지 사용)

주의:
- 서버는 이 프로그램이 켜고, 끝나거나 오류가 나도 반드시 끈다.
- 결과는 runs/<시각>_analyst_<데이터>_<모델>/ 에 report.md, report.html, result.json, log.jsonl로 남는다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from llm_lab.apps.analyst.runner import DEFAULT_HELP_LEVEL, DEFAULT_MAX_STEPS, DEFAULT_QUESTION, HELP_LEVELS, run_analysis
from llm_lab.core.agent import RunLog
from llm_lab.core.llm import LlamaServer, LocalLLM, find_model
from llm_lab.errors import LabError

DEFAULT_PORT = 8103
DEFAULT_THREADS = 4


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, start the local LLM server, run the analysis and print where the report is."""
    parser = argparse.ArgumentParser(prog="python -m llm_lab.apps.analyst", description="로컬 LLM 분석 리포트 에이전트")
    parser.add_argument("--data", required=True, type=Path, help="데이터 폴더(예: data/cs_tickets). input/의 CSV만 읽습니다.")
    parser.add_argument("--question", default=DEFAULT_QUESTION, help="분석 질문")
    parser.add_argument("--model", default="4B", help="runtime/models 안 모델 파일 이름 일부(예: 2B, 4B)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--help-level", type=int, default=DEFAULT_HELP_LEVEL, choices=sorted(HELP_LEVELS),
                        help="코드 도움 수준: 0 도구만, 1 결과마다 힌트(기본), 2 힌트+시작 전 훑어보기")
    parser.add_argument("--out", type=Path, default=None, help="결과 폴더(생략하면 runs/ 아래 새 폴더)")
    args = parser.parse_args(argv)

    try:
        model_path = find_model(args.model)
        log = RunLog("analyst", args.data.name, model_path.name, out_dir=args.out)
        print(f"결과 폴더: {log.dir}")
        with LlamaServer(model_path, port=args.port, threads=args.threads, log_path=log.dir / "server.log") as server:
            log.record("server_ready", load_seconds=round(server.load_seconds, 2), port=args.port, threads=args.threads)
            result = run_analysis(
                args.data,
                llm=LocalLLM(server.base_url),
                log=log,
                question=args.question,
                max_steps=args.max_steps,
                help_level=args.help_level,
            )
    except LabError as error:
        print(f"오류: {error.user_message}", file=sys.stderr)
        if error.detail:
            print(f"상세: {error.detail}", file=sys.stderr)
        return 1
    summary = result["summary"]
    print(f"집계 {result['queries_run']}번, 멈춘 이유: {result['stop_reason']}")
    print(f"발견 {len(result['findings'])}개 중 코드 확인 {result['verified_count']}개")
    print(f"걸린 시간 {summary['total_seconds']}초 (LLM {summary['llm_seconds']}초, 호출 {summary['llm_calls']}번)")
    print(f"보고서: {log.dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
