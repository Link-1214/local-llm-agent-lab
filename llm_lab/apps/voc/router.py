"""
Local LLM Lab - VOC Router Policy (2B → 4B → 클라우드)

역할:
- 한 단계의 답(표본 1~2개)에서 넘김 신호를 계산하고, 고른 신호에 걸린 건만 다음 단계로 넘긴다(D-011).

넘김 신호:
- invalid: 답이 형식에 안 맞거나 그 건의 답이 빠짐(신호 a). 어떤 정책이든 항상 넘긴다.
- disagree: 같은 모델의 두 표본이 세 라벨 중 하나라도 다름(신호 b, 표본 2개 필요)
- disagree_type: 두 표본의 문의유형이 다름(신호 b의 약한 판, 표본 2개 필요)
- lowconf: 모델이 말한 확신이 기준 이하(신호 c, 기본 3 이하)
- rule: 본문 단서 단어가 유형 둘 이상을 가리키거나, 모델 답과 다른 유형을 가리킴(신호 d, labels.rule_flag)
- 여러 신호는 +로 잇는다. 예: `invalid+disagree_type+rule`

다음 단계에서 받아들이는 규칙 (agree):
- 위 단계에 유효한 답이 있으면, 이 단계 답의 문의유형이 위 단계 표본 중 하나와 같을 때만 받아들인다(두 모델 일치, 신호 b).
- 위 단계 답이 모두 무효였으면 이 단계 답이 유효하기만 하면 받아들인다.
- 마지막 로컬 단계에서도 받아들이지 못한 건은 클라우드(모의) 또는 재검토 목록으로 간다.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from llm_lab.apps.voc.classify import Sample
from llm_lab.apps.voc.labels import rule_flag
from llm_lab.errors import LabError

SIGNAL_NAMES = ("invalid", "disagree", "disagree_type", "lowconf", "rule")
TWO_SAMPLE_SIGNALS = ("disagree", "disagree_type")
DEFAULT_LOW_CONFIDENCE = 3


class RouterError(LabError):
    """Raised when a routing option is not understood."""

    default_message = "라우터 설정을 확인해 주세요."


@dataclass(frozen=True)
class SignalSet:
    """Escalation signals chosen for one run; invalid is always included."""

    names: tuple[str, ...]
    low_confidence: int = DEFAULT_LOW_CONFIDENCE

    @property
    def needs_two_samples(self) -> bool:
        """Return True when a self-consistency signal is selected."""
        return any(name in TWO_SAMPLE_SIGNALS for name in self.names)

    @property
    def label(self) -> str:
        """Return the '+'-joined signal names."""
        return "+".join(self.names)


@dataclass
class TierDecision:
    """Signals computed for one item at one tier and whether the tier keeps it."""

    flags: dict[str, bool] = field(default_factory=dict)
    accepted: bool = False
    reasons: list[str] = field(default_factory=list)


def parse_signals(spec: str, *, low_confidence: int = DEFAULT_LOW_CONFIDENCE) -> SignalSet:
    """Return a SignalSet from text like 'disagree_type+rule' (invalid is added automatically)."""
    names = [name.strip() for name in spec.split("+") if name.strip()]
    unknown = [name for name in names if name not in SIGNAL_NAMES]
    if unknown:
        raise RouterError(f"모르는 신호 {unknown}입니다. 고를 수 있는 신호: {', '.join(SIGNAL_NAMES)}")
    if not 1 <= low_confidence <= 5:
        raise RouterError("확신 기준(--low-confidence)은 1~5 사이여야 합니다.")
    ordered = ["invalid"] + [name for name in SIGNAL_NAMES if name in names and name != "invalid"]
    return SignalSet(names=tuple(ordered), low_confidence=low_confidence)


def compute_flags(samples: Sequence[Sample], text: str, *, low_confidence: int = DEFAULT_LOW_CONFIDENCE) -> dict[str, bool]:
    """Return every signal for one item from its samples (first sample is the answer; second is the check)."""
    first = samples[0] if samples else Sample(labels=None)
    flags = {
        "invalid": not first.valid,
        "lowconf": first.valid and (first.confidence or 0) <= low_confidence,
        "rule": rule_flag(text, first.labels),
    }
    if len(samples) >= 2:
        second = samples[1]
        both_valid = first.valid and second.valid
        flags["disagree"] = (not second.valid) or (both_valid and first.labels != second.labels)
        flags["disagree_type"] = (not second.valid) or (both_valid and first.labels.type != second.labels.type)  # type: ignore[union-attr]
    return flags


def first_tier_decision(flags: dict[str, bool], signals: SignalSet) -> TierDecision:
    """Keep the item at the first tier unless any chosen signal fires."""
    reasons = [name for name in signals.names if flags.get(name)]
    return TierDecision(flags=flags, accepted=not reasons, reasons=reasons)


def next_tier_decision(flags: dict[str, bool], samples: Sequence[Sample], previous_samples: Sequence[Sample]) -> TierDecision:
    """Accept a higher tier's answer when it agrees on type with any valid lower-tier sample (or lower tier was all invalid)."""
    first = samples[0] if samples else Sample(labels=None)
    if not first.valid:
        return TierDecision(flags=flags, accepted=False, reasons=["invalid"])
    previous_types = {sample.labels.type for sample in previous_samples if sample.labels is not None}
    if previous_types and first.labels.type not in previous_types:  # type: ignore[union-attr]
        return TierDecision(flags=flags, accepted=False, reasons=["models_disagree"])
    return TierDecision(flags=flags, accepted=True)
