"""
Local LLM Lab - VOC Labels

역할:
- VOC 분류의 세 라벨 목록(문의유형·감정·긴급도)과, 한 번에 여러 건을 받는 JSON 스키마를 정한다(D-010: enum, 한 줄, 이유 칸 없음).
- 모델 답을 검사하고 라벨로 바꾼다.
- 코드 규칙 신호(d): 본문에 문의유형 단서 단어가 둘 이상이거나, 단서가 가리키는 유형과 모델 답이 다르면 표시한다.

주의:
- 단서 단어 목록은 데이터 설계도의 문장을 아는 사람이 썼다. 실제 회사 VOC에 쓰려면 실제 글로 다시 맞춰야 한다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

TYPE_LABELS = ("배송", "교환반품", "환불", "결제", "계정", "상품")
SENTIMENT_LABELS = ("긍정", "중립", "부정")
URGENCY_LABELS = ("낮음", "보통", "높음")
CONFIDENCE_VALUES = (1, 2, 3, 4, 5)
LABEL_FIELDS = ("type", "sentiment", "urgency")
KOREAN_FIELD_NAMES = {"type": "문의유형", "sentiment": "감정", "urgency": "긴급도"}
# 답 JSON의 키. 처음엔 한 글자 키(i,t,e,u,c)였으나 2B가 긴급도를 거의 모두 "낮음"으로 골라 뜻이 드러나는 키로 바꿨다.
NUMBER_KEY = "번호"
TYPE_KEY = "유형"
SENTIMENT_KEY = "감정"
URGENCY_KEY = "긴급도"
CONFIDENCE_KEY = "확신"

TYPE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "배송": ("배송", "택배", "도착", "안 왔", "운송장", "출고", "터미널", "배송지"),
    "교환반품": ("교환", "반품", "회수", "돌려보내"),
    "환불": ("환불", "취소", "돌려주", "돌려받", "차액"),
    "결제": ("결제", "카드", "할부", "입금", "적립금", "승인", "세금계산서"),
    "계정": ("로그인", "비밀번호", "아이디", "탈퇴", "회원", "인증", "계정", "수신 동의"),
    "상품": ("재입고", "사이즈표", "소재", "정품", "사용법", "유통기한", "상품 페이지", "상세 페이지", "품절"),
}


@dataclass(frozen=True)
class Labels:
    """One classification: inquiry type, sentiment and urgency."""

    type: str
    sentiment: str
    urgency: str

    def as_dict(self) -> dict[str, str]:
        """Return the labels keyed by internal field name."""
        return {"type": self.type, "sentiment": self.sentiment, "urgency": self.urgency}


def batch_schema(batch_size: int) -> dict[str, Any]:
    """Return the JSON schema for one batch reply: exactly batch_size rows with enum labels and a 1-5 confidence."""
    row_schema = {
        "type": "object",
        "properties": {
            NUMBER_KEY: {"type": "integer", "enum": list(range(1, batch_size + 1))},
            TYPE_KEY: {"type": "string", "enum": list(TYPE_LABELS)},
            SENTIMENT_KEY: {"type": "string", "enum": list(SENTIMENT_LABELS)},
            URGENCY_KEY: {"type": "string", "enum": list(URGENCY_LABELS)},
            CONFIDENCE_KEY: {"type": "integer", "enum": list(CONFIDENCE_VALUES)},
        },
        "required": [NUMBER_KEY, TYPE_KEY, SENTIMENT_KEY, URGENCY_KEY, CONFIDENCE_KEY],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"r": {"type": "array", "items": row_schema, "minItems": batch_size, "maxItems": batch_size}},
        "required": ["r"],
        "additionalProperties": False,
    }


def validate_batch_reply(data: Any, batch_size: int) -> list[str]:
    """Return Korean issues for a batch reply (wrong count, unknown labels, missing or repeated numbers)."""
    if not isinstance(data, dict) or not isinstance(data.get("r"), list):
        return ['답은 {"r": [...]} 형태여야 합니다.']
    issues: list[str] = []
    seen_numbers: set[int] = set()
    for row in data["r"]:
        if parse_row(row) is None:
            issues.append(f"목록에 없는 값이 있습니다: {row}")
            continue
        number = row.get(NUMBER_KEY)
        if not isinstance(number, int) or not 1 <= number <= batch_size:
            issues.append(f"{NUMBER_KEY}는 1~{batch_size} 사이 번호여야 합니다(지금 {number!r}).")
        elif number in seen_numbers:
            issues.append(f"{number}번 문의가 두 번 나왔습니다.")
        seen_numbers.add(number)
    missing = [number for number in range(1, batch_size + 1) if number not in seen_numbers]
    if missing:
        issues.append(f"{missing}번 문의의 답이 없습니다. 문의마다 하나씩 답하세요.")
    return issues


def parse_row(row: Any) -> tuple[Labels, int] | None:
    """Return (labels, confidence) for one reply row, or None when any value is outside the label sets."""
    if not isinstance(row, dict):
        return None
    type_label, sentiment, urgency = row.get(TYPE_KEY), row.get(SENTIMENT_KEY), row.get(URGENCY_KEY)
    confidence = row.get(CONFIDENCE_KEY)
    if type_label not in TYPE_LABELS or sentiment not in SENTIMENT_LABELS or urgency not in URGENCY_LABELS:
        return None
    if confidence not in CONFIDENCE_VALUES:
        return None
    return Labels(type=type_label, sentiment=sentiment, urgency=urgency), int(confidence)


def keyword_types(text: str) -> list[str]:
    """Return the inquiry types whose clue words appear in the text, in label order."""
    return [type_label for type_label in TYPE_LABELS if any(word in text for word in TYPE_KEYWORDS[type_label])]


def rule_flag(text: str, labels: Labels | None) -> bool:
    """Flag an item whose text points at two or more types, or at a type the model did not choose."""
    hinted_types = keyword_types(text)
    if len(hinted_types) >= 2:
        return True
    return bool(hinted_types) and labels is not None and labels.type not in hinted_types
