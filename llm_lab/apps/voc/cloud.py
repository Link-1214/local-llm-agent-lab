"""
Local LLM Lab - VOC Cloud Tier (Claude)

역할:
- 로컬에서 끝내지 못한 건을 클라우드(Claude)로 넘길 때의 토큰과 예상 비용을 센다(D-011).
- 기본은 모의 실행이다. 실제로 부르지 않고, 넘긴 건수·추정 토큰·예상 비용만 남긴다.
- 선택 기능: 환경변수 ANTHROPIC_API_KEY가 있고 명령에 --allow-cloud를 직접 붙였을 때만 실제 Messages API를 부른다.

가격 출처 (PRICE_SOURCE):
- claude-api 스킬(Claude Code 2.1.341 내장)의 "Current Models" 표, 표 자체의 캐시 날짜 2026-11-03, 이 코드에 옮긴 날 2026-12-11.
- Anthropic 직접 API 표준 단가(USD / 100만 토큰). Bedrock·Vertex 가격은 다르다. 배치 API(50% 할인)·캐시 할인은 넣지 않았다.
- 값이 바뀌면 `--prices <json>`으로 표를 바꿔 넣는다(PRICE_FILE_EXAMPLE 참고). 회사 계약 단가가 있으면 그것을 쓴다.

중요 정책:
- 키 값은 읽어서 요청 헤더에 넣을 때 외에는 어디에도 쓰지 않는다(기록·출력·파일 금지).
- 실제 호출은 표준 라이브러리 urllib로 한다. D-006(표준 라이브러리만, pip 설치 없음) 때문에 공식 SDK를 쓰지 않는다.
- 실제 호출 경로는 이 저장소에서 한 번도 실행하지 않았다(키·승인 없음). 켜기 전에 사용자 승인을 받는다(D-011).

토큰 추정 [추정]:
- 입력 = 호출마다 지시문 SYSTEM_OVERHEAD_TOKENS + 글자 수 × TOKENS_PER_CHAR, 출력 = 건당 OUTPUT_TOKENS_PER_ITEM.
- 한국어 글자당 토큰 수는 Claude 토크나이저로 재지 않은 가정값이다. Opus 5.5는 생각(thinking)을 끌 수 없어 그 토큰이 더 붙을 수 있다.
- 참고 실측(로컬 Qwen 토크나이저, 2026-12-11): 지시문 약 354토큰, 문의 1건 약 45~55토큰(약 75글자), 답 약 32토큰/건.
  가정값(글자당 1.0, 지시문 450, 답 30)은 이보다 조금 넉넉하게 잡았다.
"""

from __future__ import annotations

import json
import math
import os
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from llm_lab.core.llm import LLMReply, LLMTimings
from llm_lab.errors import LLMError, LabError

ENV_KEY_NAME = "ANTHROPIC_API_KEY"
API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"
DEFAULT_CLOUD_MODEL = "claude-opus-5-5"
PRICE_SOURCE = "claude-api 스킬 내장 모델표(캐시 2026-11-03), 2026-12-11 옮김. Anthropic 직접 API 표준 단가, USD/100만 토큰"
PRICE_FILE_EXAMPLE = '[{"model_id": "claude-haiku-5-5", "label": "Haiku 5.5", "input_per_mtok": 0.10, "output_per_mtok": 0.50}]'


class CloudError(LabError):
    """Raised when the cloud price table or the optional Claude call cannot be used."""

    default_message = "클라우드 단계를 사용할 수 없습니다."


@dataclass(frozen=True)
class ModelPrice:
    """Standard per-million-token prices of one Claude model."""

    model_id: str
    label: str
    input_per_mtok: float
    output_per_mtok: float


@dataclass(frozen=True)
class CostAssumptions:
    """Token-estimate assumptions for items sent to the cloud tier [추정]."""

    tokens_per_char: float = 1.0
    system_overhead_tokens: int = 450
    items_per_call: int = 10
    output_tokens_per_item: int = 30


DEFAULT_PRICES = (
    ModelPrice("claude-haiku-5-5", "Haiku 5.5", 0.10, 0.50),
    ModelPrice("claude-sonnet-5-5", "Sonnet 5.5", 2.00, 10.00),
    ModelPrice("claude-opus-5-5", "Opus 5.5", 4.00, 20.00),
)


def load_prices(path: Path | None) -> tuple[ModelPrice, ...]:
    """Return the default price table, or one read from a JSON list file."""
    if path is None:
        return DEFAULT_PRICES
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return tuple(
            ModelPrice(str(row["model_id"]), str(row.get("label", row["model_id"])), float(row["input_per_mtok"]), float(row["output_per_mtok"]))
            for row in payload
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise CloudError(f"가격 파일을 읽을 수 없습니다: {path}. 예: {PRICE_FILE_EXAMPLE}", detail=str(error)) from error


def estimate_tokens(texts: Sequence[str], assumptions: CostAssumptions) -> tuple[int, int]:
    """Return estimated (input_tokens, output_tokens) to classify the texts in batched cloud calls."""
    if not texts:
        return 0, 0
    calls = math.ceil(len(texts) / assumptions.items_per_call)
    text_tokens = sum(len(text) for text in texts) * assumptions.tokens_per_char
    input_tokens = round(calls * assumptions.system_overhead_tokens + text_tokens)
    return input_tokens, len(texts) * assumptions.output_tokens_per_item


def cost_table(
    escalated_texts: Sequence[str],
    all_texts: Sequence[str],
    *,
    prices: Sequence[ModelPrice],
    assumptions: CostAssumptions,
) -> dict[str, Any]:
    """Return estimated cloud cost of the escalated items versus sending every item to the cloud, per model."""
    escalated_tokens = estimate_tokens(escalated_texts, assumptions)
    all_tokens = estimate_tokens(all_texts, assumptions)
    rows = []
    for price in prices:
        escalated_usd = _usd(escalated_tokens, price)
        all_usd = _usd(all_tokens, price)
        rows.append(
            {
                "model_id": price.model_id,
                "label": price.label,
                "input_per_mtok": price.input_per_mtok,
                "output_per_mtok": price.output_per_mtok,
                "escalated_usd": escalated_usd,
                "all_cloud_usd": all_usd,
                "per_1000_items_usd": round(all_usd / max(1, len(all_texts)) * 1000, 4),
                "saving_percent": round(100 * (1 - escalated_usd / all_usd), 1) if all_usd else None,
            }
        )
    return {
        "price_source": PRICE_SOURCE,
        "assumptions": asdict(assumptions),
        "escalated_items": len(escalated_texts),
        "all_items": len(all_texts),
        "escalated_tokens": {"input": escalated_tokens[0], "output": escalated_tokens[1]},
        "all_cloud_tokens": {"input": all_tokens[0], "output": all_tokens[1]},
        "rows": rows,
    }


def real_cloud_allowed(allow_cloud_flag: bool) -> tuple[bool, str]:
    """Return (allowed, Korean reason). Real calls need both the explicit flag and the key in the environment."""
    if not allow_cloud_flag:
        return False, "모의 실행(--allow-cloud 없음): 넘긴 건수·토큰·예상 비용만 셉니다."
    if not os.environ.get(ENV_KEY_NAME):
        return False, f"--allow-cloud를 줬지만 환경변수 {ENV_KEY_NAME}가 없어 모의 실행합니다."
    return True, "실제 Claude 호출을 켰습니다(--allow-cloud + 환경변수 키)."


class ClaudeClassifier:
    """Optional real Claude client with LocalLLM's chat() shape. Never constructed unless real_cloud_allowed()."""

    def __init__(self, model_id: str = DEFAULT_CLOUD_MODEL, *, timeout_seconds: float = 120) -> None:
        self.model_id = model_id
        self.timeout_seconds = timeout_seconds

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        seed: int = 7,
    ) -> LLMReply:
        """Send one Messages API request; temperature and seed are ignored (not accepted by API version 2026-10-21)."""
        system_text = "\n".join(message["content"] for message in messages if message["role"] == "system")
        payload: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": max(1024, max_tokens * 4),
            "system": system_text,
            "messages": [message for message in messages if message["role"] != "system"],
            "output_config": {"effort": "low"},
        }
        if schema is not None:
            payload["output_config"]["format"] = {"type": "json_schema", "schema": _relax_schema(schema)}
        started = time.perf_counter()
        response = self._post(payload)
        wall_seconds = round(time.perf_counter() - started, 2)
        if response.get("stop_reason") == "refusal":
            raise LLMError("Claude가 이 요청을 거절했습니다.", detail=json.dumps(response.get("stop_details"), ensure_ascii=False))
        text = "".join(block.get("text", "") for block in response.get("content", []) if block.get("type") == "text")
        usage = response.get("usage") or {}
        timings = LLMTimings(
            prompt_tokens=int(usage.get("input_tokens", 0)),
            predicted_tokens=int(usage.get("output_tokens", 0)),
            cached_tokens=int(usage.get("cache_read_input_tokens", 0)),
            wall_seconds=wall_seconds,
        )
        data = None
        if schema is not None:
            try:
                data = json.loads(text)
            except json.JSONDecodeError as error:
                raise LLMError("Claude의 답을 JSON으로 읽을 수 없습니다.", detail=text[:300]) from error
        return LLMReply(text=text, data=data, timings=timings, finish_reason=str(response.get("stop_reason", "")))

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            API_URL,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "content-type": "application/json",
                "x-api-key": os.environ.get(ENV_KEY_NAME, ""),
                "anthropic-version": API_VERSION,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")[:300]
            raise LLMError(f"Claude API가 오류를 돌려줬습니다(HTTP {error.code}).", detail=body) from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise LLMError("Claude API에 연결할 수 없습니다.", detail=str(error)) from error


def _relax_schema(schema: Any) -> Any:
    """Drop array length limits that the cloud structured-output validator may not accept; code still checks counts."""
    if isinstance(schema, dict):
        return {key: _relax_schema(value) for key, value in schema.items() if key not in ("minItems", "maxItems")}
    if isinstance(schema, list):
        return [_relax_schema(value) for value in schema]
    return schema


def _usd(tokens: tuple[int, int], price: ModelPrice) -> float:
    input_tokens, output_tokens = tokens
    return round(input_tokens / 1_000_000 * price.input_per_mtok + output_tokens / 1_000_000 * price.output_per_mtok, 6)
