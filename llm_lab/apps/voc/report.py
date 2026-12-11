"""
Local LLM Lab - VOC Report Files

역할:
- 실행 폴더에 classified.csv(건별 최종 라벨과 처리 단계), escalated.csv(넘긴 건과 사유), report.html, result.json을 쓴다.
- report.html의 정확도 자리는 비워 둔다. 앱은 정답을 모르므로, 채점(score.py)이 끝난 뒤 그 자리를 채운다.

주의:
- CSV는 엑셀에서 한글이 깨지지 않게 UTF-8 BOM으로 쓴다.
"""

from __future__ import annotations

import csv
import html
from pathlib import Path
from typing import Any

from llm_lab.apps.voc.labels import KOREAN_FIELD_NAMES
from llm_lab.core.agent import write_json
from llm_lab.core.charts import bar_chart_svg, html_page, kpi_card_html

SCORE_START = "<!-- VOC_SCORE_START -->"
SCORE_END = "<!-- VOC_SCORE_END -->"
CSV_ENCODING = "utf-8-sig"
TIER_LABELS = {"cloud": "클라우드(모의)"}
SIGNAL_LABELS = {
    "invalid": "형식 실패",
    "disagree": "두 표본 불일치",
    "disagree_type": "두 표본 유형 불일치",
    "lowconf": "낮은 확신",
    "rule": "코드 규칙(유형 단서)",
    "models_disagree": "두 모델 유형 불일치",
}
MAX_DISAGREEMENT_SAMPLES = 12


def write_outputs(run_dir: Path, result: dict[str, Any]) -> None:
    """Write classified.csv, escalated.csv, report.html and result.json into the run folder."""
    _write_classified(run_dir / "classified.csv", result)
    _write_escalated(run_dir / "escalated.csv", result)
    (run_dir / "report.html").write_text(build_report_html(result), encoding="utf-8")
    write_json(run_dir / "result.json", result)


def tier_label(tier: str, result: dict[str, Any]) -> str:
    """Return a Korean display name for a tier (cloud shows whether it was simulated)."""
    if tier == "cloud":
        return "클라우드(실제)" if result.get("cloud", {}).get("mode") == "real" else TIER_LABELS["cloud"]
    return tier


def build_report_html(result: dict[str, Any]) -> str:
    """Return the standalone report page (counts, throughput, cost, disagreements, empty score slot)."""
    counts = result["counts"]
    total = result["n_items"]
    kpis = "".join(
        [
            kpi_card_html("문의 수", f"{total:,}건", f"경로 {result['route']}, 신호 {result['signals']}"),
            kpi_card_html("로컬에서 끝냄", f"{result['local_share'] * 100:.1f}%", f"클라우드로 {counts.get('cloud', 0)}건"),
            kpi_card_html("처리 속도", f"{result['throughput']['items_per_minute']}건/분", f"전체 {result['throughput']['total_seconds']}초(모델 올리기 포함)"),
            kpi_card_html("배치 크기", f"{result['batch_size']}건/호출", f"첫 단계 표본 {result['first_tier_samples']}개"),
        ]
    )
    tier_chart = bar_chart_svg(
        [(tier_label(tier, result), float(count)) for tier, count in counts.items()],
        title="최종 처리 단계별 건수",
        width=720,
    )
    sections = [
        f'<div class="kpis">{kpis}</div>',
        f'<div class="card">{tier_chart}</div>',
        "<h2>단계별 속도 [실측]</h2>",
        _tier_table(result),
        "<h2>클라우드 예상 비용 [추정]</h2>",
        _cost_html(result),
        "<h2>넘김 사유</h2>",
        _reason_table(result),
        "<h2>모델끼리 엇갈린 예 (정답과 무관, 앱이 본 것)</h2>",
        _disagreement_table(result),
        "<h2>채점</h2>",
        f'{SCORE_START}<div class="note">아직 채점하지 않았습니다. '
        f'<code>python -m llm_lab.apps.voc.score &lt;이 폴더&gt; data/{html.escape(result["dataset"])}</code>를 실행하면 이 자리에 정확도가 들어갑니다.</div>{SCORE_END}',
    ]
    subtitle = f"{result['dataset']} · 모델 {', '.join(result['models'].values())} · 클라우드 {result['cloud']['note']}"
    return html_page("VOC 분류 배치 결과", "".join(sections), subtitle=subtitle)


def _tier_table(result: dict[str, Any]) -> str:
    rows = ["<table><tr><th>단계</th><th>모델</th><th>처리 건수</th><th>건당 표본</th><th>시간(초)</th><th>건/분</th><th>LLM 호출</th><th>입력 토큰</th><th>답 토큰</th><th>건·표본당 답 토큰</th></tr>"]
    for stat in result["tier_stats"].values():
        rows.append(
            "<tr>" + "".join(
                f"<td>{html.escape(str(value))}</td>"
                for value in (
                    stat["tier"], stat["model"], stat["items"], stat["samples_per_item"], stat["seconds"], stat["items_per_minute"],
                    stat["llm_calls"], f"{stat['prompt_tokens']:,}", f"{stat['predicted_tokens']:,}", stat["predicted_tokens_per_item_sample"],
                )
            ) + "</tr>"
        )
    rows.append("</table>")
    return "".join(rows)


def _cost_html(result: dict[str, Any]) -> str:
    cost = result["cost"]
    rows = ["<table><tr><th>모델</th><th>입력 $/100만</th><th>출력 $/100만</th><th>넘긴 건만</th><th>전부 클라우드</th><th>1,000건당(전부)</th><th>절감</th></tr>"]
    for row in cost["rows"]:
        saving = "-" if row["saving_percent"] is None else f"{row['saving_percent']}%"
        rows.append(
            f"<tr><td>{html.escape(row['label'])} (<code>{html.escape(row['model_id'])}</code>)</td><td>{row['input_per_mtok']}</td><td>{row['output_per_mtok']}</td>"
            f"<td>${row['escalated_usd']:.4f}</td><td>${row['all_cloud_usd']:.4f}</td><td>${row['per_1000_items_usd']:.3f}</td><td>{saving}</td></tr>"
        )
    rows.append("</table>")
    assumptions = cost["assumptions"]
    note = (
        f"넘긴 {cost['escalated_items']}건 / 전체 {cost['all_items']}건. 토큰 추정: 입력 {cost['escalated_tokens']['input']:,}·출력 {cost['escalated_tokens']['output']:,}"
        f"(전부 클라우드면 입력 {cost['all_cloud_tokens']['input']:,}·출력 {cost['all_cloud_tokens']['output']:,}). "
        f"가정: 글자당 {assumptions['tokens_per_char']}토큰, 호출당 지시문 {assumptions['system_overhead_tokens']}토큰, 호출당 {assumptions['items_per_call']}건, 건당 답 {assumptions['output_tokens_per_item']}토큰. "
        f"가격 출처: {cost['price_source']}. 클라우드 정확도는 측정 필요 (회사에서). 로컬 전기·장비 비용은 넣지 않았습니다."
    )
    return "".join(rows) + f'<div class="note">{html.escape(note)}</div>'


def _reason_table(result: dict[str, Any]) -> str:
    reason_counts: dict[tuple[str, str], int] = {}
    for item in result["items"]:
        for tier, tier_record in item["tiers"].items():
            for reason in tier_record["reasons"]:
                reason_counts[(tier, reason)] = reason_counts.get((tier, reason), 0) + 1
    if not reason_counts:
        return '<div class="note">넘긴 건이 없습니다.</div>'
    rows = ["<table><tr><th>단계</th><th>사유</th><th>건수</th></tr>"]
    for (tier, reason), count in sorted(reason_counts.items()):
        rows.append(f"<tr><td>{html.escape(tier)}</td><td>{html.escape(SIGNAL_LABELS.get(reason, reason))}</td><td>{count}</td></tr>")
    rows.append("</table>")
    return "".join(rows)


def _disagreement_table(result: dict[str, Any]) -> str:
    rows = []
    for item in result["items"]:
        answers = []
        for tier, tier_record in item["tiers"].items():
            for index, sample in enumerate(tier_record["samples"], start=1):
                answers.append((f"{tier}#{index}", sample))
        distinct = {None if sample is None else (sample["t"], sample["e"], sample["u"]) for _, sample in answers}
        if len(answers) >= 2 and len(distinct) >= 2:
            rows.append((item, answers))
        if len(rows) >= MAX_DISAGREEMENT_SAMPLES:
            break
    if not rows:
        return '<div class="note">엇갈린 답이 없습니다(표본이 하나뿐인 실행이면 비교할 답이 없습니다).</div>'
    lines = ["<table><tr><th>문의번호</th><th>본문</th><th>답(유형/감정/긴급도/확신)</th><th>최종</th></tr>"]
    for item, answers in rows:
        answer_text = "<br>".join(
            f"{html.escape(name)}: " + ("무효" if sample is None else html.escape(f"{sample['t']}/{sample['e']}/{sample['u']}/{sample['c']}"))
            for name, sample in answers
        )
        lines.append(
            f"<tr><td>{html.escape(item['id'])}</td><td>{html.escape(item['text'])}</td><td>{answer_text}</td><td>{html.escape(tier_label(item['final_tier'], result))}</td></tr>"
        )
    lines.append("</table>")
    return "".join(lines)


def _write_classified(path: Path, result: dict[str, Any]) -> None:
    header = ["문의번호", "접수일시", *KOREAN_FIELD_NAMES.values(), "처리단계", "확신", "신호", "본문"]
    with path.open("w", encoding=CSV_ENCODING, newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for item in result["items"]:
            final = item["final"] or {}
            first_tier = result["tiers"][0]
            fired = [name for name, value in item["tiers"].get(first_tier, {}).get("flags", {}).items() if value]
            writer.writerow(
                [
                    item["id"], item["received_at"], final.get("t", ""), final.get("e", ""), final.get("u", ""),
                    tier_label(item["final_tier"], result), final.get("c", ""), "+".join(fired), item["text"],
                ]
            )


def _write_escalated(path: Path, result: dict[str, Any]) -> None:
    header = ["문의번호", "넘긴 단계", "도착 단계", "사유", "단계별 답", "본문"]
    with path.open("w", encoding=CSV_ENCODING, newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for item in result["items"]:
            escalated_from = [tier for tier, record in item["tiers"].items() if not record["accepted"]]
            if not escalated_from:
                continue
            reasons = "; ".join(
                f"{tier}: " + "+".join(SIGNAL_LABELS.get(reason, reason) for reason in item["tiers"][tier]["reasons"]) for tier in escalated_from
            )
            answers = "; ".join(
                f"{tier}#{index}=" + ("무효" if sample is None else f"{sample['t']}/{sample['e']}/{sample['u']}/{sample['c']}")
                for tier, record in item["tiers"].items()
                for index, sample in enumerate(record["samples"], start=1)
            )
            writer.writerow([item["id"], ",".join(escalated_from), tier_label(item["final_tier"], result), reasons, answers, item["text"]])
