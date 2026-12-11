"""
Local LLM Lab - VOC App Command Line

역할:
- `python -m llm_lab.apps.voc --data data/voc_tickets --route <local-2B|local-4B|cascade> [--signal ...] [--limit N]
   [--batch 1] [--samples 1|2] [--port 8105] [--threads 4] [--prices 가격.json] [--allow-cloud] [--cloud-model ...]`
- 단계마다 로컬 LLM 서버를 켜고 반드시 끈다.

주의:
- 채점(answer/ 대조)은 여기서 하지 않는다. 끝에 안내하는 score 명령을 따로 실행한다(D-003).
- --allow-cloud는 환경변수 키가 있을 때만 실제로 Claude를 부른다. 사용자 승인 없이 켜지 않는다(D-011).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from llm_lab.apps.voc.classify import ChatModel
from llm_lab.apps.voc.cloud import DEFAULT_CLOUD_MODEL, load_prices
from llm_lab.apps.voc.pipeline import route_tiers, run_voc
from llm_lab.apps.voc.report import write_outputs
from llm_lab.apps.voc.router import DEFAULT_LOW_CONFIDENCE, parse_signals
from llm_lab.core.agent import RunLog
from llm_lab.core.llm import LlamaServer, LocalLLM, find_model
from llm_lab.errors import LabError

DEFAULT_PORT = 8105


def main(argv: list[str] | None = None) -> int:
    """Run the VOC batch once and print where the outputs are."""
    parser = argparse.ArgumentParser(prog="python -m llm_lab.apps.voc", description="VOC 분류 배치 + 하이브리드 라우터")
    parser.add_argument("--data", type=Path, required=True, help="데이터 폴더(input/ 포함), 예: data/voc_tickets")
    parser.add_argument("--route", default="cascade", help="local-2B, local-4B, cascade(2B → 4B → 클라우드)")
    parser.add_argument("--signal", default="invalid", help="넘김 신호를 +로 이음: invalid, disagree, disagree_type, lowconf, rule")
    parser.add_argument("--low-confidence", type=int, default=DEFAULT_LOW_CONFIDENCE, help="lowconf 신호 기준(이 값 이하면 넘김, 기본 3)")
    parser.add_argument("--samples", type=int, default=1, choices=(1, 2), help="첫 단계 표본 수. 2면 신호 비교용 두 번째 답도 받음")
    parser.add_argument("--batch", type=int, default=1, help="한 번에 보내는 문의 수(기본 1. 2B는 10건씩 묶으면 15~25%% 빨라지지만 유형 정확도가 약 15%%p 떨어졌음)")
    parser.add_argument("--limit", type=int, default=None, help="앞에서부터 N건만")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"llama-server 포트(기본 {DEFAULT_PORT})")
    parser.add_argument("--threads", type=int, default=4, help="llama-server 스레드 수(기본 4)")
    parser.add_argument("--prices", type=Path, default=None, help="클라우드 가격표 JSON(없으면 코드 안 기본표)")
    parser.add_argument("--allow-cloud", action="store_true", help="환경변수 키가 있을 때 실제 Claude 호출(승인 후에만)")
    parser.add_argument("--cloud-model", default=DEFAULT_CLOUD_MODEL, help=f"실제 호출 모델(기본 {DEFAULT_CLOUD_MODEL})")
    args = parser.parse_args(argv)

    dataset_dir = args.data.resolve()
    if dataset_dir.name == "input":
        dataset_dir = dataset_dir.parent
    try:
        signals = parse_signals(args.signal, low_confidence=args.low_confidence)
        tiers = route_tiers(args.route)
        model_names = {tier: find_model(tier).name for tier in tiers}
        prices = load_prices(args.prices)
        run_model = model_names[tiers[0]] if len(tiers) == 1 else f"{args.route}-{'-'.join(tiers)}"
        log = RunLog("voc", dataset_dir.name, run_model)
        print(f"실행 폴더: {log.dir}")

        @contextmanager
        def open_tier(tier: str) -> Iterator[ChatModel]:
            model_path = find_model(tier)
            print(f"모델 {model_path.name} 올리는 중 (포트 {args.port}, 스레드 {args.threads})...", flush=True)
            with LlamaServer(model_path, port=args.port, threads=args.threads, log_path=log.dir / f"server_{tier}.log") as server:
                log.record("server_ready", tier=tier, model=model_path.name, load_seconds=round(server.load_seconds, 1), port=args.port, threads=args.threads)
                yield LocalLLM(server.base_url)

        result = run_voc(
            dataset_dir, route=args.route, signals=signals, open_tier=open_tier, log=log, model_names=model_names,
            batch_size=args.batch, first_tier_samples=args.samples, limit=args.limit, allow_cloud=args.allow_cloud,
            cloud_model=args.cloud_model, prices=prices, progress=True,
        )
        write_outputs(log.dir, result)
    except LabError as error:
        print(f"실패: {error.user_message}", file=sys.stderr)
        if error.detail:
            print(f"  상세: {error.detail}", file=sys.stderr)
        return 1

    counts = result["counts"]
    print(f"문의 {result['n_items']}건 → " + ", ".join(f"{tier} {count}건" for tier, count in counts.items()))
    print(f"로컬에서 끝냄 {result['local_share'] * 100:.1f}% / 처리 속도 {result['throughput']['items_per_minute']}건/분 ({result['throughput']['total_seconds']}초)")
    print(result["cloud"]["note"])
    print(f"결과: {log.dir / 'report.html'}")
    print(f"채점: python -m llm_lab.apps.voc.score \"{log.dir}\" \"{dataset_dir}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
