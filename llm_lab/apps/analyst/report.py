"""
Local LLM Lab - Analyst Report Writer

역할:
- 실행 결과(result.json과 같은 내용)를 비개발자가 읽는 한국어 보고서로 쓴다.
  `report.md`(차트는 같은 폴더의 chart_N.svg를 그림으로 연결)와 `report.html`(SVG를 안에 넣은 한 파일).
- 차트는 발견마다 하나: 그 조건의 일별 값과 평소값(같은 요일 중앙값 또는 기간 밖 평균), 주장한 기간 강조.

주의:
- LLM이 쓴 글(report_text, purpose)은 그대로 옮기되 HTML에서는 escape한다.
- "확인됨"은 코드가 숫자를 다시 재서 맞은 것만이다. LLM 주장과 코드 확인값을 나란히 보여 준다.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import TYPE_CHECKING, Any

from llm_lab.core.charts import html_page, line_chart_svg

if TYPE_CHECKING:
    from llm_lab.apps.analyst.findings import FindingCheck

STATUS_WORDS = {"ran": "실행", "finish": "마침", "invalid": "형식 실패", "loop": "반복", "llm_error": "LLM 오류"}


def write_report(run_dir: Path, result: dict[str, Any], checks: list[FindingCheck]) -> None:
    """Write report.md, report.html and chart_N.svg files into run_dir."""
    charts: dict[int, str] = {}
    for check in checks:
        if not check.chart_labels:
            continue
        svg = finding_chart_svg(check)
        charts[check.number] = svg
        (run_dir / f"chart_{check.number}.svg").write_text(svg, encoding="utf-8")
    (run_dir / "report.md").write_text(build_markdown(result, charts), encoding="utf-8")
    (run_dir / "report.html").write_text(build_html(result, charts), encoding="utf-8")


def finding_chart_svg(check: FindingCheck) -> str:
    """Return a line chart of the finding's daily series with the claimed period shaded."""
    finding = check.finding
    target = f"{finding.get('column')}={finding.get('value')}" if finding.get("column") else "전체"
    title = f"발견 {check.number}: {finding.get('table')} · {target} · {check.metric_label}"
    labels = [label[5:] for label in check.chart_labels]
    return line_chart_svg(
        labels,
        {"실제": check.chart_values, "평소": check.chart_baselines},
        title=title,
        highlight=check.highlight,
        highlight_label="주장한 기간",
    )


def build_markdown(result: dict[str, Any], charts: dict[int, str]) -> str:
    """Return the Korean Markdown report."""
    summary = result.get("summary", {})
    lines = [
        f"# 분석 리포트: {result['dataset']}",
        "",
        f"- **질문:** {result['question']}",
        f"- **모델:** {result['model']} · 코드 도움 수준 {result['help_level']}({result['help_label']})",
        f"- **걸린 시간:** {_minutes(summary.get('total_seconds', 0))} (LLM {_minutes(summary.get('llm_seconds', 0))}, 호출 {summary.get('llm_calls', 0)}번)",
        f"- **조사:** 집계 {result['queries_run']}번 · 멈춘 이유: {result['stop_reason']} · 같은 집계 반복 시도 {result['loop_attempts']}번",
        f"- **발견:** {len(result['findings'])}개 중 코드 확인 {result['verified_count']}개",
        "",
        "## 요약 (LLM이 쓴 글)",
        "",
        "> " + (result.get("report_text") or "(LLM이 요약을 쓰지 못했습니다.)").replace("\n", "\n> "),
        "",
        "## 찾은 것",
        "",
    ]
    if not result["findings"]:
        lines.append("LLM이 발견을 내지 못했습니다." + (f" 문제: {'; '.join(result['findings_issues'][:2])}" if result["findings_issues"] else ""))
    else:
        lines += ["| # | 코드 확인 | 기간 | 대상 | 지표 | LLM 주장 | 코드가 잰 값 | 근거 |", "|---|---|---|---|---|---|---|---|"]
        for number, finding in enumerate(result["findings"], start=1):
            lines.append("| " + " | ".join(_finding_cells(number, finding)) + " |")
        lines.append("")
        for number, finding in enumerate(result["findings"], start=1):
            check = finding["check"]
            lines.append(f"- 발견 {number}: **{check['status']}** — {check['reason']}")
        for number in charts:
            lines += ["", f"![발견 {number} 차트](chart_{number}.svg)"]
    lines += ["", "## 조사 과정", "", "| 단계 | 결과 | LLM이 밝힌 목적 | 집계 | 코드 힌트 |", "|---|---|---|---|---|"]
    for step in result["steps"]:
        hint_text = "<br>".join(_md_cell(hint.lstrip("- ")) for hint in step["hints"]) or "-"
        detail = step["description"] or ("; ".join(step["issues"][:1]) if step["issues"] else "-")
        lines.append(
            f"| Q{step['number']} | {STATUS_WORDS.get(step['status'], step['status'])} | {_md_cell(step['purpose'])} | {_md_cell(detail)} | {hint_text} |"
        )
    if result.get("prescan"):
        lines += ["", "## 코드가 미리 훑어본 후보 (도움 수준 2)", ""] + [_md_cell(line) for line in result["prescan"]]
    lines += [
        "",
        "## 읽는 법",
        "",
        "- **코드 확인:** LLM이 말한 기간·대상·배율을 코드가 원본 데이터로 다시 계산해 맞으면 \"확인됨\"입니다.",
        "- **평소:** 건수는 같은 요일의 중앙값, 평균은 그 기간 밖의 평균입니다.",
        "- 차트는 `report.html`을 브라우저로 열면 한 화면에서 볼 수 있습니다.",
        "",
    ]
    return "\n".join(lines)


def build_html(result: dict[str, Any], charts: dict[int, str]) -> str:
    """Return the standalone HTML twin of the Markdown report with inline SVG charts."""
    summary = result.get("summary", {})
    escape = html.escape
    parts = [
        '<div class="note">'
        f"<b>질문:</b> {escape(result['question'])}<br>"
        f"<b>모델:</b> {escape(result['model'])} · 코드 도움 수준 {result['help_level']}({escape(result['help_label'])})<br>"
        f"<b>걸린 시간:</b> {_minutes(summary.get('total_seconds', 0))} (LLM {_minutes(summary.get('llm_seconds', 0))}) · "
        f"집계 {result['queries_run']}번 · 멈춘 이유: {escape(result['stop_reason'])} · 반복 시도 {result['loop_attempts']}번<br>"
        f"<b>발견:</b> {len(result['findings'])}개 중 코드 확인 {result['verified_count']}개</div>",
        "<h2>요약 (LLM이 쓴 글)</h2>",
        f'<div class="note">{escape(result.get("report_text") or "(LLM이 요약을 쓰지 못했습니다.)")}</div>',
        "<h2>찾은 것</h2>",
    ]
    if result["findings"]:
        header = "".join(f"<th>{name}</th>" for name in ("#", "코드 확인", "기간", "대상", "지표", "LLM 주장", "코드가 잰 값", "근거", "설명"))
        rows = []
        for number, finding in enumerate(result["findings"], start=1):
            cells = _finding_cells(number, finding) + [finding["check"]["reason"]]
            color = "#dcfce7" if finding["check"]["verified"] else "#fee2e2"
            rows.append(f'<tr style="background:{color}">' + "".join(f"<td>{escape(str(cell))}</td>" for cell in cells) + "</tr>")
        parts.append(f"<table><tr>{header}</tr>{''.join(rows)}</table>")
        parts.append('<div class="charts">' + "".join(f'<div class="card">{svg}</div>' for svg in charts.values()) + "</div>")
    else:
        parts.append("<p>LLM이 발견을 내지 못했습니다.</p>")
    parts.append("<h2>조사 과정</h2>")
    step_rows = []
    for step in result["steps"]:
        detail = step["description"] or ("; ".join(step["issues"][:1]) if step["issues"] else "-")
        hints = "<br>".join(escape(hint.lstrip("- ")) for hint in step["hints"]) or "-"
        step_rows.append(
            f"<tr><td>Q{step['number']}</td><td>{escape(STATUS_WORDS.get(step['status'], step['status']))}</td>"
            f"<td>{escape(step['purpose'])}</td><td>{escape(detail)}</td><td>{hints}</td></tr>"
        )
    parts.append("<table><tr><th>단계</th><th>결과</th><th>LLM이 밝힌 목적</th><th>집계</th><th>코드 힌트</th></tr>" + "".join(step_rows) + "</table>")
    if result.get("prescan"):
        parts.append("<h2>코드가 미리 훑어본 후보 (도움 수준 2)</h2><ul>" + "".join(f"<li>{escape(line.lstrip('- '))}</li>" for line in result["prescan"]) + "</ul>")
    return html_page(f"분석 리포트: {result['dataset']}", "".join(parts), subtitle="로컬 LLM 분석 에이전트 · 확인됨은 코드가 다시 계산해 맞은 발견만")


def _finding_cells(number: int, finding: dict[str, Any]) -> list[str]:
    check = finding["check"]
    period = finding.get("start_date") if finding.get("start_date") == finding.get("end_date") else f"{finding.get('start_date')}~{finding.get('end_date')}"
    target = f"{finding.get('table')} · {finding.get('column')}={finding.get('value')}" if finding.get("column") else f"{finding.get('table')} 전체"
    direction = "증가" if finding.get("direction") == "up" else "감소"
    measured = f"{check['actual_ratio']:.2f}배 (평소 {check['baseline_value']} → {check['window_value']})" if check.get("actual_ratio") is not None else "-"
    mark = "확인됨" if check["verified"] else f"확인 안 됨({check['status']})"
    return [str(number), mark, str(period), _md_cell(target), _md_cell(str(finding.get("metric"))), f"{finding.get('ratio')}배 {direction}", measured, f"Q{finding.get('evidence_query_index')}"]


def _md_cell(text: str) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def _minutes(seconds: float) -> str:
    seconds = float(seconds or 0)
    if seconds < 60:
        return f"{seconds:.0f}초"
    return f"{int(seconds // 60)}분 {int(seconds % 60)}초"
