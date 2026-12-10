"""
Dashboard - 명령줄

쓰는 법 (10_Local_LLM_Agent 폴더에서):
- `python -m llm_lab.apps.dashboard --data data/cs_tickets --model 4B`
  옵션: `--port 8102`, `--threads 4`, `--attempts 3`, `--out <run 폴더>`
- 대화형 수정: `python -m llm_lab.apps.dashboard --data data/cs_tickets --from runs/<폴더> --edit "결제 문의만 일별로 보여줘"`
- 채점(정답지 대조)은 따로: `python -m llm_lab.apps.dashboard.score runs/<폴더> data/cs_tickets`

결과: runs/<시각>_dashboard_<데이터>_<모델>/ 에 dashboard.html, spec.json, result.json, log.jsonl, server.log
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from llm_lab.core.agent import RunLog
from llm_lab.core.llm import LlamaServer, LocalLLM, find_model
from llm_lab.core.table import load_input_folder
from llm_lab.errors import LabError
from llm_lab.apps.dashboard.edit import edit_dashboard
from llm_lab.apps.dashboard.pipeline import build_dashboard

DEFAULT_PORT = 8102
DEFAULT_THREADS = 4


def main(argv: list[str] | None = None) -> int:
    """Run the dashboard builder and return a process exit code."""
    parser = argparse.ArgumentParser(prog="python -m llm_lab.apps.dashboard", description="표를 주면 대시보드 HTML을 만듭니다.")
    parser.add_argument("--data", type=Path, required=True, help="데이터 폴더(input/ 아래 CSV를 읽음)")
    parser.add_argument("--model", default="4B", help="runtime/models 안 모델 파일 이름 일부(예 2B, 4B)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--attempts", type=int, default=3, help="LLM 단계마다 수정 횟수 상한")
    parser.add_argument("--out", type=Path, default=None, help="결과 폴더(기본: runs/ 아래 새 폴더)")
    parser.add_argument("--edit", default=None, help="대화형 수정 요청(한국어)")
    parser.add_argument("--from", dest="from_dir", type=Path, default=None, help="수정할 이전 run 폴더(spec.json)")
    arguments = parser.parse_args(argv)
    if bool(arguments.edit) != bool(arguments.from_dir):
        parser.error("--edit와 --from은 함께 써야 합니다.")

    try:
        tables = load_input_folder(arguments.data)
        model_path = find_model(arguments.model)
        dataset_name = arguments.data.resolve().name
        app_name = "dashboard_edit" if arguments.edit else "dashboard"
        log = RunLog(app_name, dataset_name, model_path.stem, out_dir=arguments.out)
        print(f"결과 폴더: {log.dir}", flush=True)
        with LlamaServer(model_path, port=arguments.port, threads=arguments.threads, log_path=log.dir / "server.log") as server:
            log.record("server_ready", load_seconds=round(server.load_seconds, 1), port=arguments.port, threads=arguments.threads)
            llm = LocalLLM(server.base_url)
            if arguments.edit:
                outcome = edit_dashboard(
                    tables, llm, log, from_dir=arguments.from_dir, request=arguments.edit,
                    dataset_name=dataset_name, model_name=model_path.stem, max_attempts=arguments.attempts,
                )
            else:
                outcome = build_dashboard(
                    tables, llm, log, dataset_name=dataset_name, model_name=model_path.stem, max_attempts=arguments.attempts
                )
    except LabError as error:
        print(f"오류: {error.user_message}", file=sys.stderr)
        if error.detail:
            print(f"상세: {error.detail}", file=sys.stderr)
        return 2

    result = outcome.result
    timings = result["timings"]
    print(f"대시보드: {outcome.html_path}")
    for step_name, report in result["steps"].items():
        state = "통과" if report["ok"] else "LLM 실패 → 기본값"
        print(f"- {step_name}: {state}, 시도 {report['attempts']}회, LLM {report['llm_seconds']}초")
    print(f"KPI {result['kpi_count']}개(LLM {result['llm_kpi_count']}), 차트 {result['chart_count']}개(LLM {result['llm_chart_count']}), 튀는 날 표시 {len(result['anomalies'])}건")
    print(f"전체 {timings['total_seconds']}초, LLM {timings['llm_calls']}회 {timings['llm_seconds']}초, 답 {timings['predicted_tokens']}토큰")
    print(f"채점: python -m llm_lab.apps.dashboard.score \"{result['run_dir']}\" \"{arguments.data}\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())
