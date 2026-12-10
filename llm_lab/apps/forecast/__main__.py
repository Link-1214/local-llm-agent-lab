"""
Local LLM Lab - Forecast App Command Line

역할:
- `python -m llm_lab.apps.forecast --data data/cs_tickets [--horizon 14] [--model 4B] [--port 8104] [--threads 4]`
- 로컬 LLM 서버를 켜고, 예측 에이전트를 한 번 돌리고, 서버를 반드시 끈다.

주의:
- 채점(answer/ 대조)은 여기서 하지 않는다. 끝에 안내하는 score 명령을 따로 실행한다(D-003).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from llm_lab.apps.forecast.pipeline import run_forecast
from llm_lab.core.agent import RunLog
from llm_lab.core.llm import LlamaServer, LocalLLM, find_model
from llm_lab.errors import LabError

DEFAULT_PORT = 8104


def main(argv: list[str] | None = None) -> int:
    """Run the forecasting agent once and print where the outputs are."""
    parser = argparse.ArgumentParser(prog="python -m llm_lab.apps.forecast", description="로컬 LLM 예측 에이전트")
    parser.add_argument("--data", type=Path, required=True, help="데이터 폴더(input/ 포함), 예: data/cs_tickets")
    parser.add_argument("--horizon", type=int, default=14, help="예측할 날 수(기본 14)")
    parser.add_argument("--model", default="4B", help="runtime/models 안 모델 파일 이름 일부(기본 4B)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"llama-server 포트(기본 {DEFAULT_PORT})")
    parser.add_argument("--threads", type=int, default=4, help="llama-server 스레드 수(기본 4)")
    parser.add_argument("--target", choices=("rows", "sum"), default="rows", help="rows: 하루 행 수(기본), sum: LLM이 고른 수치 열의 하루 합계")
    args = parser.parse_args(argv)

    dataset_dir = args.data.resolve()
    dataset_name = dataset_dir.parent.name if dataset_dir.name == "input" else dataset_dir.name
    try:
        model_path = find_model(args.model)
        log = RunLog("forecast", dataset_name, model_path.name)
        print(f"실행 폴더: {log.dir}")
        print(f"모델 {model_path.name} 올리는 중 (포트 {args.port}, 스레드 {args.threads})...")
        with LlamaServer(model_path, port=args.port, threads=args.threads, log_path=log.dir / "server.log") as server:
            log.record("server_ready", load_seconds=round(server.load_seconds, 1), port=args.port, threads=args.threads)
            result = run_forecast(
                dataset_dir, llm=LocalLLM(server.base_url), log=log, horizon=args.horizon, allow_measure=args.target == "sum"
            )
    except LabError as error:
        print(f"실패: {error.user_message}", file=sys.stderr)
        if error.detail:
            print(f"  상세: {error.detail}", file=sys.stderr)
        return 1

    chosen = result["chosen"]
    direct = result["backtest"]["llm_direct"]
    print(f"예측 대상: {result['target']['table']}.{result['target']['date_column']} ({result['target']['kind']})")
    print(f"LLM 후보: {', '.join(item['label'] for item in result['backtest']['candidates'])}")
    print(f"선택: {chosen['label']} (검증 MAPE {chosen['backtest_mape']}%), LLM 1순위 {chosen['llm_favourite']}")
    print(f"LLM 직접 예측 검증 MAPE: {direct['mape']}%  /  기준선 seasonal_naive: {result['backtest']['baseline_seasonal_naive']['mape']}%")
    for line in result["explanation"]["lines"]:
        print(f"  {line}")
    print(f"걸린 시간 {result['run']['total_seconds']}초 (LLM {result['run']['llm_seconds']}초, {result['run']['llm_calls']}회)")
    print(f"결과: {log.dir / 'forecast.html'}")
    print(f"채점: python -m llm_lab.apps.forecast.score \"{log.dir}\" \"{dataset_dir}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
