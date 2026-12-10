"""
Local LLM Lab - Agent Loop Helpers

역할:
- "LLM 판단 → 코드 검증 → 틀린 곳을 돌려줘 수정" 반복을 한 함수(ask_json)로 묶는다(D-004).
- 실행 기록(RunLog)을 runs/<시각>_<앱>_<데이터>_<모델>/log.jsonl에 남긴다(D-005 측정표의 재료).

중요 정책:
- 수정 요청은 앞 대화 뒤에 덧붙인다. 앞부분이 그대로라 서버가 입력을 재사용해 다시 읽지 않는다(00_speed.md).
- 횟수 상한을 넘기면 실패를 숨기지 않고 ok=False로 돌려준다. 앱은 코드 기본값으로 대체하고 그 사실을 기록한다.
- 다시 물을 때는 seed와 온도를 조금씩 바꾼다. 같은 seed·온도면 작은 모델이 같은 답을 그대로 되풀이했다(앱 3개 실측).
- stop_on_repeat=True면 지적을 받고도 글자 하나 다르지 않은 답이 올 때 더 묻지 않고 멈춘다(기본 꺼짐, 앱별로 켬).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from llm_lab.core.llm import LLMReply, LocalLLM
from llm_lab.errors import LLMError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "runs"


@dataclass
class AskResult:
    """Outcome of one validated LLM step."""

    data: Any
    ok: bool
    attempts: int
    issues: list[str] = field(default_factory=list)
    llm_seconds: float = 0.0


class RunLog:
    """Append-only JSONL log of one app run plus total LLM time and tokens."""

    def __init__(self, app_name: str, dataset_name: str, model_name: str, *, out_dir: Path | None = None) -> None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.dir = out_dir or RUNS_DIR / f"{stamp}_{app_name}_{dataset_name}_{_short_model(model_name)}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "log.jsonl"
        self.app_name = app_name
        self.dataset_name = dataset_name
        self.model_name = model_name
        self.started = time.perf_counter()
        self.llm_seconds = 0.0
        self.prompt_tokens = 0
        self.predicted_tokens = 0
        self.llm_calls = 0
        self.record("run_start", app=app_name, dataset=dataset_name, model=model_name)

    def record(self, step: str, **fields: Any) -> None:
        """Append one event line with elapsed seconds since the run started."""
        entry = {"t": round(time.perf_counter() - self.started, 2), "step": step, **fields}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    def record_reply(self, step: str, attempt: int, reply: LLMReply) -> None:
        """Log one LLM reply with its timings and add it to the run totals."""
        self.llm_calls += 1
        self.llm_seconds += reply.timings.wall_seconds
        self.prompt_tokens += reply.timings.prompt_tokens
        self.predicted_tokens += reply.timings.predicted_tokens
        self.record(step, attempt=attempt, reply=reply.text[:4000], timings=asdict(reply.timings))

    def summary(self) -> dict[str, Any]:
        """Return totals for the scoreboard."""
        return {
            "app": self.app_name,
            "dataset": self.dataset_name,
            "model": self.model_name,
            "total_seconds": round(time.perf_counter() - self.started, 1),
            "llm_seconds": round(self.llm_seconds, 1),
            "llm_calls": self.llm_calls,
            "prompt_tokens": self.prompt_tokens,
            "predicted_tokens": self.predicted_tokens,
        }


def ask_json(
    llm: LocalLLM,
    *,
    messages: list[dict[str, str]],
    schema: dict[str, Any],
    log: RunLog,
    step: str,
    validate: Callable[[Any], list[str]] | None = None,
    max_attempts: int = 3,
    max_tokens: int = 600,
    temperature: float = 0.2,
    stop_on_repeat: bool = False,
) -> AskResult:
    """Ask for schema-shaped JSON, check it with code, and feed issues back until it passes."""
    conversation = list(messages)
    issues: list[str] = []
    data: Any = None
    started = time.perf_counter()
    previous_text: str | None = None
    for attempt in range(1, max_attempts + 1):
        attempt_temperature = min(0.8, temperature + 0.2 * (attempt - 1))
        try:
            reply = llm.chat(
                conversation, schema=schema, max_tokens=max_tokens, temperature=attempt_temperature, seed=7 + attempt
            )
        except LLMError as error:
            issues = [error.user_message]
            log.record(f"{step}.error", attempt=attempt, error=error.user_message, detail=error.detail)
            conversation = list(messages)
            continue
        log.record_reply(step, attempt, reply)
        data = reply.data
        issues = validate(data) if validate else []
        if not issues:
            return AskResult(data=data, ok=True, attempts=attempt, llm_seconds=round(time.perf_counter() - started, 2))
        log.record(f"{step}.issues", attempt=attempt, issues=issues)
        if stop_on_repeat and reply.text == previous_text:
            log.record(f"{step}.repeated", attempt=attempt, note="지적을 받고도 같은 답을 되풀이해 멈춤")
            break
        previous_text = reply.text
        conversation = conversation + [
            {"role": "assistant", "content": reply.text},
            {"role": "user", "content": "다음 문제를 고쳐 전체 JSON을 다시 쓰세요.\n" + "\n".join(f"{number}. {issue}" for number, issue in enumerate(issues, start=1))},
        ]
    log.record(f"{step}.gave_up", attempts=attempt, issues=issues)
    return AskResult(
        data=data, ok=False, attempts=attempt, issues=issues, llm_seconds=round(time.perf_counter() - started, 2)
    )


def write_json(path: Path, payload: Any) -> None:
    """Write UTF-8 pretty JSON."""
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def _short_model(model_name: str) -> str:
    return model_name.replace("Qwen3.5-", "q").replace("-Q4_K_M", "").replace(".gguf", "")
