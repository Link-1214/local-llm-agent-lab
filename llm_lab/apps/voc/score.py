"""
Local LLM Lab - VOC Scoring

역할:
- VOC 실행 결과(result.json)를 정답(answer/hidden_<표>.csv의 문의유형·감정·긴급도·애매여부)과 비교한다(D-003, D-011).
- 핵심 표: "로컬에서 끝낸 비율 vs 로컬에서 끝낸 건의 정확도". 첫 단계(보통 2B)의 답과 신호로,
  신호를 바꿔 가며 넘겼다면 어땠을지 다시 계산한다(모델을 다시 돌리지 않음).
- 넘김 적중(escalation precision): 넘긴 건 중 첫 단계 답이 실제로 틀렸던 비율. 넘김 재현율: 틀린 건 중 넘긴 비율.
- 클라우드 정확도는 모른다. 실제로 부르지 않았으므로 "측정 필요 (회사에서)"로 남긴다.

중요 정책:
- answer/를 읽는 것은 이 모듈과 시험뿐이다. 앱(pipeline.py)은 읽지 않는다.
- 정확도는 세 라벨이 모두 맞아야 맞음(exact)으로 센다. 라벨별 정확도를 함께 낸다.
- tools/scoreboard.py가 보여 주도록 맨 위에 평평한 요약 값(local_share, accuracy 등)을 둔다.

쓰는 법:
    python -m llm_lab.apps.voc.score runs/<실행 폴더> data/voc_tickets
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llm_lab.apps.voc.labels import KOREAN_FIELD_NAMES, LABEL_FIELDS
from llm_lab.apps.voc.report import SCORE_END, SCORE_START
from llm_lab.core.agent import write_json
from llm_lab.errors import LabError

PAYLOAD_KEYS = {"type": "t", "sentiment": "e", "urgency": "u"}
AMBIGUITY_COLUMN = "애매여부"
AMBIGUOUS_VALUE = "애매"
CLOUD_UNKNOWN = "측정 필요 (회사에서)"
MAX_ERROR_SAMPLES = 15

Truth = dict[str, dict[str, Any]]


class VocScoreError(LabError):
    """Raised when a VOC run or its answer file cannot be scored."""

    default_message = "VOC 실행 결과를 채점할 수 없습니다."


def score_run(run_dir: Path, dataset_dir: Path) -> dict[str, Any]:
    """Return local share, accuracy by tier and label, escalation precision, a signal sweep and cost estimates."""
    result = _read_json(Path(run_dir) / "result.json")
    truth = read_truth(Path(dataset_dir))
    items = [item for item in result["items"] if item["id"] in truth]
    if not items:
        raise VocScoreError("실행 결과의 문의번호가 정답과 하나도 겹치지 않습니다.", detail=f"run={run_dir}")
    first_tier = result["tiers"][0]
    cloud_real = result.get("cloud", {}).get("mode") == "real"
    local_items = [item for item in items if item["final_tier"] != "cloud"]
    local_accuracy = _accuracy([item["final"] for item in local_items], [truth[item["id"]] for item in local_items])

    first_answers = [_first_sample(item, first_tier) for item in items]
    first_truths = [truth[item["id"]] for item in items]
    escalated_first = [not item["tiers"].get(first_tier, {}).get("accepted", False) for item in items]
    first_wrong = [not _correct(answer, label_truth)["exact"] for answer, label_truth in zip(first_answers, first_truths)]
    first_type_wrong = [not _correct(answer, label_truth)["type"] for answer, label_truth in zip(first_answers, first_truths)]
    escalation = _precision_recall(escalated_first, first_wrong)
    type_escalation = _precision_recall(escalated_first, first_type_wrong)

    cost_rows = result["cost"]["rows"]
    headline_cost = next((row for row in cost_rows if row["model_id"] == result.get("cloud", {}).get("model_id")), cost_rows[-1])
    score = {
        "dataset": result.get("dataset"),
        "route": result.get("route"),
        "signals": result.get("signals"),
        "models": result.get("models"),
        "n": len(items),
        "local_share": round(len(local_items) / len(items), 4),
        "accuracy": local_accuracy["exact"],
        "type_accuracy": local_accuracy["type"],
        "sentiment_accuracy": local_accuracy["sentiment"],
        "urgency_accuracy": local_accuracy["urgency"],
        "escalation_precision": escalation["precision"],
        "escalation_recall": escalation["recall"],
        "first_tier_error_rate": round(sum(first_wrong) / len(items), 4),
        "type_escalation_precision": type_escalation["precision"],
        "type_escalation_recall": type_escalation["recall"],
        "first_tier_type_error_rate": round(sum(first_type_wrong) / len(items), 4),
        "items_per_minute": result.get("throughput", {}).get("items_per_minute"),
        "minutes": round(result.get("throughput", {}).get("total_seconds", 0) / 60, 1),
        "cloud_model": headline_cost["model_id"],
        "cloud_cost_usd": headline_cost["escalated_usd"],
        "all_cloud_cost_usd": headline_cost["all_cloud_usd"],
        "cloud_accuracy": None if cloud_real else CLOUD_UNKNOWN,
        "by_tier": _by_tier(items, truth, result, cloud_real),
        "first_tier_baseline": {"tier": first_tier, **_accuracy(first_answers, first_truths)},
        "escalation_detail": escalation,
        "signal_sweep": signal_sweep(items, truth, first_tier),
        "confidence_calibration": _confidence_calibration(first_answers, first_truths),
        "ambiguity": _ambiguity(items, truth, first_tier, escalated_first),
        "next_tier_on_escalated": _next_tier_on_escalated(items, truth, result["tiers"]),
        "cost_rows": cost_rows,
        "price_source": result["cost"]["price_source"],
        "errors": _error_samples(local_items, truth),
    }
    return score


def read_truth(dataset_dir: Path) -> Truth:
    """Return {id: {type, sentiment, urgency, ambiguous}} from the answer folder's hidden label file."""
    answer_key = _read_json(dataset_dir / "answer" / "answer_key.json")
    hidden_files = [table["hidden_file"] for table in answer_key.get("tables", {}).values() if table.get("hidden_file")]
    if not hidden_files:
        raise VocScoreError("이 데이터에는 숨긴 정답 라벨(hidden_file)이 없어 VOC 채점을 할 수 없습니다.")
    path = dataset_dir / hidden_files[0]
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            id_column = (reader.fieldnames or [""])[0]
            rows = list(reader)
    except OSError as error:
        raise VocScoreError(f"정답 파일을 읽을 수 없습니다: {path}", detail=str(error)) from error
    truth: Truth = {}
    for row in rows:
        labels = {field: row.get(KOREAN_FIELD_NAMES[field], "") for field in LABEL_FIELDS}
        truth[row[id_column]] = {**labels, "ambiguous": row.get(AMBIGUITY_COLUMN) == AMBIGUOUS_VALUE}
    return truth


def signal_sweep(items: list[dict[str, Any]], truth: Truth, first_tier: str) -> list[dict[str, Any]]:
    """Recompute local share and local accuracy as if each signal (always with invalid) had decided escalation."""
    answers = [_first_sample(item, first_tier) for item in items]
    truths = [truth[item["id"]] for item in items]
    flags = [item["tiers"].get(first_tier, {}).get("flags", {}) for item in items]
    has_second = any("disagree" in item_flags for item_flags in flags)

    def low_confidence(threshold: int) -> Callable[[int], bool]:
        return lambda index: answers[index] is not None and (answers[index].get("c") or 0) <= threshold

    def flag(name: str) -> Callable[[int], bool]:
        return lambda index: bool(flags[index].get(name))

    candidates: list[tuple[str, list[Callable[[int], bool]]]] = [("없음(전부 로컬)", []), ("invalid", [])]
    if has_second:
        candidates += [("disagree", [flag("disagree")]), ("disagree_type", [flag("disagree_type")])]
    candidates += [(f"lowconf<={threshold}", [low_confidence(threshold)]) for threshold in (1, 2, 3, 4)]
    candidates.append(("rule", [flag("rule")]))
    if has_second:
        candidates += [
            ("disagree_type+rule", [flag("disagree_type"), flag("rule")]),
            ("disagree+rule", [flag("disagree"), flag("rule")]),
            ("disagree_type+lowconf<=3", [flag("disagree_type"), low_confidence(3)]),
        ]
    candidates.append(("lowconf<=3+rule", [low_confidence(3), flag("rule")]))

    wrong = [not _correct(answer, label_truth)["exact"] for answer, label_truth in zip(answers, truths)]
    type_wrong = [not _correct(answer, label_truth)["type"] for answer, label_truth in zip(answers, truths)]
    rows = []
    for name, tests in candidates:
        include_invalid = name != "없음(전부 로컬)"
        escalated = [
            (include_invalid and answers[index] is None) or any(test(index) for test in tests) for index in range(len(items))
        ]
        kept_answers = [answer for answer, out in zip(answers, escalated) if not out]
        kept_truths = [label_truth for label_truth, out in zip(truths, escalated) if not out]
        kept_accuracy = _accuracy(kept_answers, kept_truths)
        exact_stats = _precision_recall(escalated, wrong)
        type_stats = _precision_recall(escalated, type_wrong)
        rows.append(
            {
                "signal": name,
                "escalated": sum(escalated),
                "local_share": round(1 - sum(escalated) / len(items), 4),
                "local_accuracy": kept_accuracy["exact"],
                "local_type_accuracy": kept_accuracy["type"],
                "precision": exact_stats["precision"],
                "recall": exact_stats["recall"],
                "type_precision": type_stats["precision"],
                "type_recall": type_stats["recall"],
            }
        )
    return rows


def write_score(run_dir: Path, score: dict[str, Any]) -> None:
    """Save score.json and replace the score slot in report.html with the score tables."""
    write_json(Path(run_dir) / "score.json", score)
    html_path = Path(run_dir) / "report.html"
    if not html_path.exists():
        return
    page = html_path.read_text(encoding="utf-8")
    start, end = page.find(SCORE_START), page.find(SCORE_END)
    if start < 0 or end < 0:
        return
    html_path.write_text(page[:start] + SCORE_START + score_html(score) + page[end:], encoding="utf-8")


def score_html(score: dict[str, Any]) -> str:
    """Return the scored sections of the report page."""
    parts = [
        '<div class="note">'
        + html.escape(
            f"로컬에서 끝낸 {score['local_share'] * 100:.1f}%의 정확도(세 라벨 모두): {_percent(score['accuracy'])}, "
            f"유형 {_percent(score['type_accuracy'])}, 감정 {_percent(score['sentiment_accuracy'])}, 긴급도 {_percent(score['urgency_accuracy'])}. "
            f"넘김 적중 {_percent(score['escalation_precision'])}(첫 단계 오답률 {_percent(score['first_tier_error_rate'])}이라 높게 보임), "
            f"넘김 재현율 {_percent(score['escalation_recall'])}. 유형 기준: 넘김 적중 {_percent(score['type_escalation_precision'])}"
            f"(유형 오답률 {_percent(score['first_tier_type_error_rate'])}), 재현율 {_percent(score['type_escalation_recall'])}. "
            f"클라우드 정확도: {score['cloud_accuracy'] or '실측'}."
        )
        + "</div>",
        "<h3>단계별 정확도 [실측]</h3>",
        _table(
            ["단계", "건수", "세 라벨 모두", "유형", "감정", "긴급도"],
            [
                [tier, row["n"], _percent(row.get("exact")) if "exact" in row else row["note"], _percent(row.get("type")), _percent(row.get("sentiment")), _percent(row.get("urgency"))]
                for tier, row in score["by_tier"].items()
            ],
        ),
        f"<h3>신호별: 로컬에서 끝낸 비율 vs 그 정확도 (첫 단계 {html.escape(score['first_tier_baseline']['tier'])} 답으로 다시 계산)</h3>",
        _table(
            ["신호(+형식 실패)", "넘김", "로컬 비율", "로컬 정확도", "로컬 유형 정확도", "넘김 적중", "넘김 재현율", "유형 기준 적중"],
            [
                [row["signal"], row["escalated"], _percent(row["local_share"]), _percent(row["local_accuracy"]), _percent(row["local_type_accuracy"]),
                 _percent(row["precision"]), _percent(row["recall"]), _percent(row["type_precision"])]
                for row in score["signal_sweep"]
            ],
        ),
        "<h3>모델이 말한 확신 vs 실제 정확도</h3>",
        _table(
            ["확신", "건수", "세 라벨 모두", "유형"],
            [[row["confidence"], row["n"], _percent(row["exact"]), _percent(row["type"])] for row in score["confidence_calibration"]],
        ),
        "<h3>애매한 문의(설계상 라벨이 논쟁적인 건)</h3>",
        _table(
            ["구분", "건수", "첫 단계 유형 정확도", "첫 단계에서 넘긴 비율"],
            [[row["group"], row["n"], _percent(row["type_accuracy"]), _percent(row["escalated_share"])] for row in score["ambiguity"]],
        ),
    ]
    next_tier = score.get("next_tier_on_escalated")
    if next_tier:
        parts += [
            "<h3>넘긴 건에서 다음 단계가 나았나</h3>",
            _table(
                ["비교", "건수", "아래 단계 정확도", "위 단계 정확도", "아래 단계 유형", "위 단계 유형"],
                [[row["pair"], row["n"], _percent(row["lower_exact"]), _percent(row["upper_exact"]), _percent(row["lower_type"]), _percent(row["upper_type"])] for row in next_tier],
            ),
        ]
    parts += [
        "<h3>로컬에서 틀린 예</h3>",
        _table(
            ["문의번호", "본문", "정답", "답", "단계", "애매"],
            [[row["id"], row["text"], row["truth"], row["answer"], row["tier"], "예" if row["ambiguous"] else ""] for row in score["errors"]],
        ),
    ]
    return "".join(parts)


def _by_tier(items: list[dict[str, Any]], truth: Truth, result: dict[str, Any], cloud_real: bool) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for tier in [*result["tiers"], "cloud"]:
        tier_items = [item for item in items if item["final_tier"] == tier]
        if tier == "cloud" and not cloud_real:
            rows[tier] = {"n": len(tier_items), "note": CLOUD_UNKNOWN}
            continue
        rows[tier] = {"n": len(tier_items), **_accuracy([item["final"] for item in tier_items], [truth[item["id"]] for item in tier_items])}
    return rows


def _next_tier_on_escalated(items: list[dict[str, Any]], truth: Truth, tiers: list[str]) -> list[dict[str, Any]]:
    rows = []
    for lower, upper in zip(tiers, tiers[1:]):
        pairs = [item for item in items if upper in item["tiers"] and lower in item["tiers"]]
        if not pairs:
            continue
        truths = [truth[item["id"]] for item in pairs]
        lower_accuracy = _accuracy([_first_sample(item, lower) for item in pairs], truths)
        upper_accuracy = _accuracy([_first_sample(item, upper) for item in pairs], truths)
        rows.append(
            {
                "pair": f"{lower} → {upper}",
                "n": len(pairs),
                "lower_exact": lower_accuracy["exact"],
                "upper_exact": upper_accuracy["exact"],
                "lower_type": lower_accuracy["type"],
                "upper_type": upper_accuracy["type"],
            }
        )
    return rows


def _confidence_calibration(answers: list[dict[str, Any] | None], truths: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for confidence in (1, 2, 3, 4, 5):
        pairs = [(answer, label_truth) for answer, label_truth in zip(answers, truths) if answer is not None and answer.get("c") == confidence]
        if pairs:
            accuracy = _accuracy([answer for answer, _ in pairs], [label_truth for _, label_truth in pairs])
            rows.append({"confidence": confidence, "n": len(pairs), "exact": accuracy["exact"], "type": accuracy["type"]})
    return rows


def _ambiguity(items: list[dict[str, Any]], truth: Truth, first_tier: str, escalated: list[bool]) -> list[dict[str, Any]]:
    rows = []
    for group, wanted in (("명확", False), ("애매", True)):
        indexes = [index for index, item in enumerate(items) if truth[item["id"]]["ambiguous"] == wanted]
        if not indexes:
            continue
        accuracy = _accuracy([_first_sample(items[index], first_tier) for index in indexes], [truth[items[index]["id"]] for index in indexes])
        rows.append(
            {
                "group": group,
                "n": len(indexes),
                "type_accuracy": accuracy["type"],
                "exact_accuracy": accuracy["exact"],
                "escalated_share": round(sum(escalated[index] for index in indexes) / len(indexes), 4),
            }
        )
    return rows


def _error_samples(local_items: list[dict[str, Any]], truth: Truth) -> list[dict[str, Any]]:
    rows = []
    for item in local_items:
        label_truth = truth[item["id"]]
        if _correct(item["final"], label_truth)["exact"]:
            continue
        answer = item["final"] or {}
        rows.append(
            {
                "id": item["id"],
                "text": item["text"],
                "truth": "/".join(label_truth[field] for field in LABEL_FIELDS),
                "answer": "/".join(str(answer.get(PAYLOAD_KEYS[field], "-")) for field in LABEL_FIELDS) + f" (확신 {answer.get('c', '-')})",
                "tier": item["final_tier"],
                "ambiguous": label_truth["ambiguous"],
            }
        )
        if len(rows) >= MAX_ERROR_SAMPLES:
            break
    return rows


def _first_sample(item: dict[str, Any], tier: str) -> dict[str, Any] | None:
    samples = item["tiers"].get(tier, {}).get("samples") or [None]
    return samples[0]


def _correct(answer: dict[str, Any] | None, label_truth: dict[str, Any]) -> dict[str, bool]:
    if answer is None:
        return {"type": False, "sentiment": False, "urgency": False, "exact": False}
    checks = {field: answer.get(PAYLOAD_KEYS[field]) == label_truth[field] for field in LABEL_FIELDS}
    return {**checks, "exact": all(checks.values())}


def _accuracy(answers: list[dict[str, Any] | None], truths: list[dict[str, Any]]) -> dict[str, Any]:
    if not answers:
        return {"exact": None, "type": None, "sentiment": None, "urgency": None}
    checks = [_correct(answer, label_truth) for answer, label_truth in zip(answers, truths)]
    return {key: round(sum(check[key] for check in checks) / len(checks), 4) for key in ("exact", "type", "sentiment", "urgency")}


def _precision_recall(escalated: list[bool], wrong: list[bool]) -> dict[str, Any]:
    escalated_count = sum(escalated)
    wrong_count = sum(wrong)
    hits = sum(1 for out, bad in zip(escalated, wrong) if out and bad)
    return {
        "escalated": escalated_count,
        "wrong": wrong_count,
        "escalated_and_wrong": hits,
        "precision": round(hits / escalated_count, 4) if escalated_count else None,
        "recall": round(hits / wrong_count, 4) if wrong_count else None,
    }


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _table(header: list[str], rows: list[list[Any]]) -> str:
    head = "".join(f"<th>{html.escape(str(cell))}</th>" for cell in header)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise VocScoreError(f"파일을 읽을 수 없습니다: {path}", detail=str(error)) from error


def main(argv: list[str] | None = None) -> int:
    """Score one VOC run folder and print the headline numbers and the signal sweep."""
    parser = argparse.ArgumentParser(prog="python -m llm_lab.apps.voc.score", description="VOC 실행 결과를 숨긴 정답과 비교합니다.")
    parser.add_argument("run_dir", type=Path, help="runs/ 아래 VOC 실행 폴더")
    parser.add_argument("dataset_dir", type=Path, help="data/<이름> 폴더 (answer/ 포함)")
    args = parser.parse_args(argv)
    try:
        score = score_run(args.run_dir, args.dataset_dir)
        write_score(args.run_dir, score)
    except LabError as error:
        print(f"채점 실패: {error.user_message}", file=sys.stderr)
        if error.detail:
            print(f"  상세: {error.detail}", file=sys.stderr)
        return 1
    print(
        f"{score['route']} ({score['signals']}) {score['n']}건: 로컬 {score['local_share'] * 100:.1f}%, "
        f"로컬 정확도 {_percent(score['accuracy'])} (유형 {_percent(score['type_accuracy'])}, 감정 {_percent(score['sentiment_accuracy'])}, "
        f"긴급도 {_percent(score['urgency_accuracy'])}), 넘김 적중 {_percent(score['escalation_precision'])}"
        f"(오답률 {_percent(score['first_tier_error_rate'])}), 유형 기준 넘김 적중 {_percent(score['type_escalation_precision'])}"
        f"·재현율 {_percent(score['type_escalation_recall'])}"
    )
    print(f"  첫 단계 전부 로컬 기준선: {score['first_tier_baseline']}")
    print("  신호별 (로컬 비율 / 로컬 정확도 / 넘김 적중 / 재현율):")
    for row in score["signal_sweep"]:
        print(f"    {row['signal']:<26} {_percent(row['local_share']):>7} {_percent(row['local_accuracy']):>7} {_percent(row['precision']):>7} {_percent(row['recall']):>7}")
    print(f"  클라우드 예상 비용({score['cloud_model']}): ${score['cloud_cost_usd']:.4f} / 전부 클라우드 ${score['all_cloud_cost_usd']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
