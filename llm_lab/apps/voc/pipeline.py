"""
Local LLM Lab - VOC Pipeline

역할:
- input/의 문의 글을 읽어, 경로(route)대로 단계별 모델에 배치로 분류시키고, 신호에 걸린 건을 다음 단계로 넘긴다.
- 경로: `local-<모델>`(한 모델만, 예 local-2B) / `cascade`(2B → 4B → 클라우드).
- 클라우드 단계는 기본 모의 실행이다. 넘긴 건수와 예상 비용만 센다(cloud.py).

중요 정책:
- answer/는 읽지 않는다(D-003). 표는 core.table.load_input_folder로만 읽는다.
- 모델 서버는 단계마다 하나씩 켜고 끈다. 같은 포트를 쓰므로 두 서버가 동시에 뜨지 않는다.
- 단계 수·속도·토큰은 RunLog 합계의 단계 전후 차이로 센다.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any

from llm_lab.apps.voc.classify import ChatModel, Sample, VocItem, classify_items
from llm_lab.apps.voc.cloud import (
    DEFAULT_CLOUD_MODEL,
    DEFAULT_PRICES,
    ClaudeClassifier,
    CostAssumptions,
    ModelPrice,
    cost_table,
    real_cloud_allowed,
)
from llm_lab.apps.voc.router import SignalSet, TierDecision, compute_flags, first_tier_decision, next_tier_decision
from llm_lab.core.agent import RunLog
from llm_lab.core.table import Table, date_column_candidates, load_input_folder
from llm_lab.errors import LabError

CASCADE_TIERS = ("2B", "4B")
CLOUD_TIER = "cloud"
SECOND_SAMPLE_TEMPERATURE = 0.7
SECOND_SAMPLE_SHUFFLE_SEED = 11

TierOpener = Callable[[str], AbstractContextManager[ChatModel]]


class VocInputError(LabError):
    """Raised when the input folder has no usable inquiry text table."""

    default_message = "문의 글 표를 찾을 수 없습니다."


def route_tiers(route: str) -> tuple[str, ...]:
    """Return the local model hints a route runs in order."""
    if route == "cascade":
        return CASCADE_TIERS
    if route.startswith("local-") and len(route) > len("local-"):
        return (route[len("local-") :],)
    raise VocInputError(f"경로 '{route}'를 모릅니다. local-2B, local-4B, cascade 중에서 고르세요.")


def load_voc_items(dataset_dir: Path, *, limit: int | None = None) -> list[VocItem]:
    """Read the inquiry table from input/: longest-text column = body, first unique non-date column = id."""
    tables = load_input_folder(dataset_dir)
    table = max(tables.values(), key=lambda candidate: len(candidate.rows))
    text_column = _longest_text_column(table)
    date_columns = date_column_candidates(table)
    id_column = next(
        (
            name
            for name in table.columns
            if name != text_column and name not in date_columns and len({row[name] for row in table.rows}) == len(table.rows)
        ),
        None,
    )
    if id_column is None:
        raise VocInputError("문의마다 다른 값이 있는 번호 열이 없습니다.", detail=f"columns={table.columns}")
    date_column = date_columns[0] if date_columns else None
    items = [
        VocItem(item_id=str(row[id_column]), received_at=str(row.get(date_column) or ""), text=str(row[text_column] or ""))
        for row in table.rows
    ]
    return items[:limit] if limit else items


def run_voc(
    dataset_dir: Path,
    *,
    route: str,
    signals: SignalSet,
    open_tier: TierOpener,
    log: RunLog,
    model_names: dict[str, str],
    batch_size: int = 1,
    first_tier_samples: int = 1,
    limit: int | None = None,
    allow_cloud: bool = False,
    cloud_model: str = DEFAULT_CLOUD_MODEL,
    prices: Sequence[ModelPrice] = DEFAULT_PRICES,
    assumptions: CostAssumptions = CostAssumptions(),
    progress: bool = False,
) -> dict[str, Any]:
    """Classify every item through the route's tiers and return the result payload (also used for result.json)."""
    started = time.perf_counter()
    tiers = route_tiers(route)
    items = load_voc_items(dataset_dir, limit=limit)
    if not items:
        raise VocInputError("분류할 문의가 없습니다.")
    sample_count = 2 if signals.needs_two_samples else max(1, min(2, first_tier_samples))
    log.record(
        "voc_start", route=route, tiers=list(tiers), signals=signals.label, items=len(items),
        batch_size=batch_size, first_tier_samples=sample_count,
    )
    records = {item.item_id: _new_record(item) for item in items}
    pending = list(items)
    tier_stats: dict[str, dict[str, Any]] = {}
    previous_tier: str | None = None

    for tier_index, tier in enumerate(tiers):
        if not pending:
            break
        before = _totals(log)
        tier_started = time.perf_counter()
        samples_needed = sample_count if tier_index == 0 else 1
        with open_tier(tier) as llm:
            sample_sets = _sample_items(llm, pending, log=log, tier=tier, batch_size=batch_size, count=samples_needed, progress=progress)
        tier_seconds = time.perf_counter() - tier_started
        still_pending: list[VocItem] = []
        for item in pending:
            samples = [sample_set[item.item_id] for sample_set in sample_sets]
            flags = compute_flags(samples, item.text, low_confidence=signals.low_confidence)
            if tier_index == 0:
                decision = first_tier_decision(flags, signals)
            else:
                previous_samples = _samples_from_payload(records[item.item_id]["tiers"][previous_tier]["samples"])
                decision = next_tier_decision(flags, samples, previous_samples)
            _store_tier(records[item.item_id], tier, samples, decision)
            if decision.accepted:
                records[item.item_id]["final_tier"] = tier
                records[item.item_id]["final"] = samples[0].as_payload()
            else:
                still_pending.append(item)
        tier_stats[tier] = _tier_stat(tier, model_names.get(tier, tier), len(pending), samples_needed, tier_seconds, before, _totals(log))
        log.record("tier_done", tier=tier, items=len(pending), accepted=len(pending) - len(still_pending), escalated=len(still_pending))
        pending = still_pending
        previous_tier = tier

    cloud_allowed, cloud_note = real_cloud_allowed(allow_cloud)
    cloud_payload = {"mode": "real" if cloud_allowed else "simulated", "note": cloud_note, "model_id": cloud_model, "items": len(pending)}
    if pending and cloud_allowed:
        cloud_samples = classify_items(ClaudeClassifier(cloud_model), pending, log=log, step=f"classify_{CLOUD_TIER}", batch_size=batch_size)
        for item in pending:
            records[item.item_id]["cloud_labels"] = cloud_samples[item.item_id].as_payload()
    for item in pending:
        records[item.item_id]["final_tier"] = CLOUD_TIER
        records[item.item_id]["final"] = records[item.item_id].get("cloud_labels")
    log.record("cloud", **cloud_payload)

    total_seconds = time.perf_counter() - started
    counts = {tier: 0 for tier in (*tiers, CLOUD_TIER)}
    for record in records.values():
        counts[record["final_tier"]] += 1
    escalated_texts = [record["text"] for record in records.values() if record["final_tier"] == CLOUD_TIER]
    return {
        "app": "voc",
        "dataset": dataset_dir.name,
        "route": route,
        "tiers": list(tiers),
        "models": {tier: model_names.get(tier, tier) for tier in tiers},
        "signals": signals.label,
        "low_confidence": signals.low_confidence,
        "first_tier_samples": sample_count,
        "batch_size": batch_size,
        "limit": limit,
        "n_items": len(items),
        "counts": counts,
        "local_share": round(1 - counts[CLOUD_TIER] / len(items), 4),
        "tier_stats": tier_stats,
        "throughput": {
            "total_seconds": round(total_seconds, 1),
            "items_per_minute": round(len(items) / (total_seconds / 60), 1) if total_seconds else None,
        },
        "cloud": cloud_payload,
        "cost": cost_table(escalated_texts, [item.text for item in items], prices=prices, assumptions=assumptions),
        "run": log.summary(),
        "items": list(records.values()),
    }


def _sample_items(
    llm: ChatModel, items: list[VocItem], *, log: RunLog, tier: str, batch_size: int, count: int, progress: bool
) -> list[dict[str, Sample]]:
    sample_sets = [classify_items(llm, items, log=log, step=f"classify_{tier}", batch_size=batch_size, progress=progress)]
    if count >= 2:
        sample_sets.append(
            classify_items(
                llm, items, log=log, step=f"classify_{tier}_check", batch_size=batch_size,
                temperature=SECOND_SAMPLE_TEMPERATURE, shuffle_seed=SECOND_SAMPLE_SHUFFLE_SEED, progress=progress,
            )
        )
    return sample_sets


def _new_record(item: VocItem) -> dict[str, Any]:
    return {"id": item.item_id, "received_at": item.received_at, "text": item.text, "tiers": {}, "final_tier": None, "final": None}


def _store_tier(record: dict[str, Any], tier: str, samples: list[Sample], decision: TierDecision) -> None:
    record["tiers"][tier] = {
        "samples": [sample.as_payload() for sample in samples],
        "flags": decision.flags,
        "accepted": decision.accepted,
        "reasons": decision.reasons,
    }


def _samples_from_payload(payloads: list[dict[str, Any] | None]) -> list[Sample]:
    return [Sample.from_payload(payload) for payload in payloads]


def _totals(log: RunLog) -> tuple[int, int, int, float]:
    return log.llm_calls, log.prompt_tokens, log.predicted_tokens, log.llm_seconds


def _tier_stat(
    tier: str,
    model_name: str,
    item_count: int,
    samples: int,
    seconds: float,
    before: tuple[int, int, int, float],
    after: tuple[int, int, int, float],
) -> dict[str, Any]:
    calls, prompt_tokens, predicted_tokens, llm_seconds = (end - start for start, end in zip(before, after))
    return {
        "tier": tier,
        "model": model_name,
        "items": item_count,
        "samples_per_item": samples,
        "seconds": round(seconds, 1),
        "llm_seconds": round(llm_seconds, 1),
        "items_per_minute": round(item_count / (seconds / 60), 1) if seconds else None,
        "llm_calls": calls,
        "prompt_tokens": prompt_tokens,
        "predicted_tokens": predicted_tokens,
        "predicted_tokens_per_item_sample": round(predicted_tokens / max(1, item_count * samples), 1),
    }


def _longest_text_column(table: Table) -> str:
    def average_length(name: str) -> float:
        values = [value for value in (row.get(name) for row in table.rows) if isinstance(value, str)]
        return sum(len(value) for value in values) / max(1, len(table.rows))

    return max(table.columns, key=average_length)
