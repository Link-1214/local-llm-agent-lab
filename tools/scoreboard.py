"""
Local LLM Lab - 채점표 (D-005)

역할:
- runs/ 아래 앱 실행 폴더를 모두 찾아, 앱별 `llm_lab.apps.<앱>.score.score_run`으로 정답과 대조한다.
- 실행 시간·LLM 호출 수와 채점 결과를 한 표로 모아 runs/scoreboard_<시각>/scoreboard.html·.md 로 쓴다.

주의:
- 채점은 answer/를 읽는다. 앱 실행 중에는 answer/를 읽지 않으므로, 채점은 실행이 끝난 뒤 이 도구에서만 한다.
- score 모듈이 없는 실행(데이터 공장 시연 등)은 시간만 적는다.
"""

from __future__ import annotations

import html
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from llm_lab.core.charts import html_page  # noqa: E402
from llm_lab.errors import LabError  # noqa: E402

RUNS_DIR = PROJECT_ROOT / "runs"
DATA_DIR = PROJECT_ROOT / "data"


def main() -> int:
    """Score every finished app run and write the scoreboard files."""
    rows = [row for run_dir in sorted(RUNS_DIR.glob("*")) if (row := _score_one(run_dir))]
    if not rows:
        print("채점할 실행 결과가 없습니다. 먼저 앱(메뉴 4~6)을 돌려 주세요.")
        return 1
    out_dir = RUNS_DIR / f"scoreboard_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True)
    markdown = _markdown(rows)
    (out_dir / "scoreboard.md").write_text(markdown, encoding="utf-8")
    (out_dir / "scoreboard.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "scoreboard.html").write_text(
        html_page("로컬 LLM 실습 채점표", _html_table(rows), subtitle=f"실행 {len(rows)}건, {time.strftime('%Y-%m-%d %H:%M')}"),
        encoding="utf-8",
    )
    print(markdown)
    print(f"\n채점표: {out_dir / 'scoreboard.html'}")
    return 0


def _score_one(run_dir: Path) -> dict[str, Any] | None:
    log_path = run_dir / "log.jsonl"
    result_path = run_dir / "result.json"
    if not log_path.exists() or not result_path.exists():
        return None
    # 앱마다 result.json 모양이 달라, 시간과 호출 수는 공통 형식인 log.jsonl에서 직접 센다.
    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    start = events[0]
    app_name, dataset_name = start.get("app", ""), start.get("dataset", "")
    row: dict[str, Any] = {
        "run": run_dir.name,
        "app": app_name,
        "dataset": dataset_name,
        "model": start.get("model", ""),
        "seconds": max(float(event.get("t", 0)) for event in events),
        "llm_calls": sum(1 for event in events if "timings" in event),
        "score": {},
    }
    module_name = f"llm_lab.apps.{app_name}.score"
    dataset_dir = DATA_DIR / dataset_name
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return row
    if not (dataset_dir / "answer").exists():
        row["score"] = {"note": "정답 폴더 없음"}
        return row
    try:
        row["score"] = module.score_run(run_dir, dataset_dir)
    except (LabError, OSError, KeyError, ValueError, TypeError) as error:
        row["score"] = {"error": f"{type(error).__name__}: {error}"}
    return row


def _flat_score(score: dict[str, Any]) -> str:
    """Return the headline metrics of one app score as short Korean text."""
    if not score:
        return ""
    if "error" in score or "note" in score:
        return str(score.get("error") or score.get("note"))
    if "role_accuracy" in score:
        return (
            f"열 역할 {score.get('role_correct')}/{score.get('role_total')}, "
            f"사건 드러남 {score.get('events_revealed')}/{score.get('events_total')}"
            f"(날짜만 {score.get('events_date_only', 0)}), 무관 표시 {score.get('unrelated_flags', 0)}"
        )
    if "events_found" in score:
        return (
            f"사건 찾음 {score.get('events_found')}/{score.get('events_total')}, 헛발견 {score.get('false_findings')}, "
            f"확인 안 됨 {score.get('unverified')}, 반복 {score.get('loop_attempts')}"
        )
    elif "local_share" in score:
        def percent(value: Any) -> str:
            return "-" if value is None else f"{value * 100:.1f}%"

        return (
            f"로컬 {percent(score.get('local_share'))}, 로컬 정확도 {percent(score.get('accuracy'))}"
            f"(유형 {percent(score.get('type_accuracy'))}, 감정 {percent(score.get('sentiment_accuracy'))}, 긴급도 {percent(score.get('urgency_accuracy'))}), "
            f"넘김 적중 {percent(score.get('escalation_precision'))}(유형 기준 {percent(score.get('type_escalation_precision'))}), {score.get('items_per_minute')}건/분, "
            f"클라우드 예상 ${score.get('cloud_cost_usd', 0):.4f} / 전부 ${score.get('all_cloud_cost_usd', 0):.4f}"
        )
    if "method" in score and isinstance(score["method"], dict):
        method = score["method"]
        direct = score.get("llm_direct") or {}
        naive = score.get("seasonal_naive") or {}
        return (
            f"MAPE 고른방법({method.get('label')}) {method.get('mape')}% / "
            f"LLM 직접 {direct.get('mape')}% / 지난주 복사 {naive.get('mape')}%"
        )
    parts = [f"{key}={value}" for key, value in score.items() if isinstance(value, (int, float, bool))]
    return ", ".join(parts)[:200]


def _markdown(rows: list[dict[str, Any]]) -> str:
    lines = ["| 앱 | 데이터 | 모델 | 시간(초) | LLM 호출 | 채점 |", "|---|---|---|---|---|---|"]
    for row in rows:
        lines.append(
            f"| {row['app']} | {row['dataset']} | {row['model']} | {row['seconds']} | {row['llm_calls']} | {_flat_score(row['score'])} |"
        )
    return "\n".join(lines)


def _html_table(rows: list[dict[str, Any]]) -> str:
    header = "<tr><th>앱</th><th>데이터</th><th>모델</th><th>시간(초)</th><th>LLM 호출</th><th>채점</th><th>실행 폴더</th></tr>"
    body = "".join(
        "<tr>"
        + "".join(
            f"<td>{html.escape(str(value))}</td>"
            for value in (row["app"], row["dataset"], row["model"], row["seconds"], row["llm_calls"], _flat_score(row["score"]), row["run"])
        )
        + "</tr>"
        for row in rows
    )
    return f'<div class="card"><table>{header}{body}</table></div>'


if __name__ == "__main__":
    sys.exit(main())
