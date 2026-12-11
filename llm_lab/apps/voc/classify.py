"""
Local LLM Lab - VOC Batch Classification

역할:
- 문의 여러 건을 한 번에 LLM에게 보내 라벨을 받는다(배치). 한 번 부를 때마다 지시문을 다시 읽는 비용을 나눠 낸다.
- 답이 형식에 안 맞으면 ask_json이 한 번 더 묻고, 그래도 안 되면 맞는 줄만 살리고 나머지는 "무효"로 남긴다(신호 a).

중요 정책:
- 지시문(system)은 모든 배치에서 글자 하나 다르지 않게 둔다. 서버가 앞부분을 재사용해 다시 읽지 않는다(00_speed.md).
- 두 번째 표본(자기 일치 신호 b)은 배치 안 순서를 섞고 온도를 올려 다시 묻는다. 같은 순서·같은 온도면 같은 답이 나온다.
- LLM은 라벨만 고른다. 이유 칸은 두지 않는다(D-010).
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from llm_lab.apps.voc.labels import NUMBER_KEY, Labels, batch_schema, parse_row, validate_batch_reply
from llm_lab.core.agent import RunLog, ask_json
from llm_lab.core.llm import LLMReply

SYSTEM_PROMPT = """너는 온라인몰 고객 문의 분류기다. 문의마다 라벨 세 개와 확신을 고른다.
문의유형:
- 배송: 배송 지연·분실·오배송, 배송지 변경, 배송 조회
- 교환반품: 교환·반품 신청과 회수, 불량·오배송 상품을 바꾸거나 돌려보내기
- 환불: 취소·반품 뒤 돈을 돌려받는 일(환불 시점·금액·계좌)
- 결제: 결제 오류, 이중 결제, 결제 수단·할부·적립금·영수증
- 계정: 로그인, 비밀번호, 아이디, 본인 인증, 회원 정보, 탈퇴
- 상품: 재고·재입고, 사이즈, 소재, 사용법, 상품 정보
감정(글쓴이):
- 긍정: 서비스·상품을 칭찬하거나 고마워함(예: 늘 잘 이용해요, 마음에 들어요)
- 부정: 불만·화남·실망을 드러냄
- 중립: 둘 다 아님. 끝인사 "감사합니다"만으로는 긍정이 아님
긴급도:
- 높음: 오늘·당장·바로·급하다는 말이 있음
- 낮음: 급하지 않다·천천히·시간 날 때라는 말이 있음
- 보통: 둘 다 없음(가장 흔함)
확신: 1(전혀 모르겠음)~5(확실함)
답 형식: {"r":[{"번호":문의 번호,"유형":문의유형,"감정":감정,"긴급도":긴급도,"확신":확신}, ...]} 문의마다 하나씩, 설명 없이."""

MAX_ATTEMPTS = 2
TOKENS_PER_ITEM = 40
REPLY_TOKEN_MARGIN = 40


class ChatModel(Protocol):
    """Anything with LocalLLM's chat signature (local server, fake LLM in tests, optional Claude client)."""

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        schema: dict[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.2,
        seed: int = 7,
    ) -> LLMReply: ...


@dataclass(frozen=True)
class VocItem:
    """One inquiry the app may read: id, received time and text (never the labels)."""

    item_id: str
    received_at: str
    text: str


@dataclass(frozen=True)
class Sample:
    """One model answer for one item; labels is None when the reply was invalid for this item."""

    labels: Labels | None
    confidence: int | None = None
    retried: bool = False

    @property
    def valid(self) -> bool:
        """Return True when the model produced usable labels."""
        return self.labels is not None

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None) -> Sample:
        """Rebuild a Sample from as_payload() output (None means invalid)."""
        if payload is None:
            return cls(labels=None)
        labels = Labels(type=payload["t"], sentiment=payload["e"], urgency=payload["u"])
        return cls(labels=labels, confidence=payload.get("c"), retried=bool(payload.get("retried")))

    def as_payload(self) -> dict[str, Any] | None:
        """Return a compact JSON form ({t,e,u,c,retried}) or None when invalid."""
        if self.labels is None:
            return None
        return {"t": self.labels.type, "e": self.labels.sentiment, "u": self.labels.urgency, "c": self.confidence, "retried": self.retried}


def classify_items(
    llm: ChatModel,
    items: Sequence[VocItem],
    *,
    log: RunLog,
    step: str,
    batch_size: int,
    temperature: float = 0.0,
    shuffle_seed: int | None = None,
    progress: bool = False,
) -> dict[str, Sample]:
    """Classify items in batches and return one Sample per item id (invalid items included)."""
    results: dict[str, Sample] = {}
    batches = [list(items[start : start + batch_size]) for start in range(0, len(items), batch_size)]
    shuffler = random.Random(shuffle_seed) if shuffle_seed is not None else None
    for batch_index, batch in enumerate(batches, start=1):
        if shuffler is not None:
            shuffler.shuffle(batch)
        results.update(_classify_batch(llm, batch, log=log, step=step, temperature=temperature))
        if progress:
            print(f"  [{step}] {min(batch_index * batch_size, len(items))}/{len(items)}건", flush=True)
    return results


def build_user_message(batch: Sequence[VocItem]) -> str:
    """Return the numbered inquiry list sent after the fixed system prompt."""
    lines = [f"{number}. {item.text}" for number, item in enumerate(batch, start=1)]
    return f"문의 {len(batch)}건:\n" + "\n".join(lines)


def _classify_batch(
    llm: ChatModel, batch: list[VocItem], *, log: RunLog, step: str, temperature: float
) -> dict[str, Sample]:
    size = len(batch)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": build_user_message(batch)}]
    result = ask_json(
        llm,  # type: ignore[arg-type]
        messages=messages,
        schema=batch_schema(size),
        log=log,
        step=step,
        validate=lambda data: validate_batch_reply(data, size),
        max_attempts=MAX_ATTEMPTS,
        max_tokens=TOKENS_PER_ITEM * size + REPLY_TOKEN_MARGIN,
        temperature=temperature,
    )
    retried = result.attempts > 1
    samples = {item.item_id: Sample(labels=None, retried=retried) for item in batch}
    rows = result.data.get("r", []) if isinstance(result.data, dict) else []
    used_numbers: set[int] = set()
    for row in rows:
        parsed = parse_row(row)
        number = row.get(NUMBER_KEY) if isinstance(row, dict) else None
        if parsed is None or not isinstance(number, int) or not 1 <= number <= size or number in used_numbers:
            continue
        used_numbers.add(number)
        labels, confidence = parsed
        samples[batch[number - 1].item_id] = Sample(labels=labels, confidence=confidence, retried=retried)
    return samples
