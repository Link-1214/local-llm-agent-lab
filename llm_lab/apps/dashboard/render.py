"""
Dashboard - HTML Rendering

역할:
- 계산이 끝난 KPI·차트·튀는 날·해설·열 역할을 인터넷 없이 열리는 HTML 한 장으로 만든다.
- 공통 차트 함수(core/charts.py)를 그대로 쓰고, 튀는 날 표시(빨간 점)만 이 모듈이 SVG에 덧붙인다.

주의:
- 빨간 점 좌표는 `line_chart_svg`의 그리기 규칙(여백 56/16/34/40, 0을 포함한 세로축)을 그대로 따라 계산한다.
  core 차트의 여백이 바뀌면 여기도 함께 바꿔야 한다(core에 markers 인자를 두자는 제안을 보고서에 남김).
- 모든 글자는 html.escape를 거친다.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Any

from llm_lab.core.charts import bar_chart_svg, html_page, kpi_card_html, line_chart_svg
from llm_lab.apps.dashboard.summary import format_number

LINE_WIDTH, LINE_HEIGHT = 720, 260
LINE_LEFT, LINE_RIGHT, LINE_TOP, LINE_BOTTOM = 56, 16, 34, 40
FALLBACK_BADGE = "LLM 실패 → 기본값"

EXTRA_STYLE = """<style>
.badge { display:inline-block; font-size:11px; padding:1px 6px; border-radius:4px; background:#fee2e2; color:#991b1b; margin-left:6px; }
.banner { background:#fff7ed; border:1px solid #fdba74; color:#9a3412; padding:8px 12px; border-radius:6px; margin:8px 0 12px; font-size:13px; }
.caption { font-size:11px; color:#6b7280; padding:2px 6px 4px; }
h2 { font-size:16px; margin:20px 0 8px; }
.flag-up { color:#b91c1c; } .flag-down { color:#1d4ed8; }
</style>"""


@dataclass
class ChartView:
    """Everything needed to draw one chart card."""

    title: str
    chart_type: str
    caption: str
    source: str = "llm"
    labels: list[str] = field(default_factory=list)
    series: dict[str, list[float | None]] = field(default_factory=dict)
    bar_items: list[tuple[str, float]] = field(default_factory=list)
    markers: list[tuple[int, float, str]] = field(default_factory=list)
    highlight: tuple[int, int] | None = None
    highlight_label: str = ""
    note: str = ""


@dataclass
class PageView:
    """Everything needed to draw the whole dashboard page."""

    title: str
    subtitle: str
    kpis: list[tuple[str, str, str, str]]
    charts: list[ChartView]
    summary_lines: list[str]
    summary_source: str
    anomalies: list[dict[str, Any]]
    roles: list[tuple[str, str, str, str]]
    fallbacks: list[str]


def render_page(view: PageView) -> str:
    """Return the standalone dashboard HTML."""
    parts = [EXTRA_STYLE]
    if view.fallbacks:
        parts.append(
            f'<div class="banner"><b>{FALLBACK_BADGE}</b>: 로컬 LLM이 횟수 안에 통과하지 못해 코드 기본값을 쓴 부분 — '
            f"{_esc(', '.join(view.fallbacks))}</div>"
        )
    parts.append('<div class="kpis">')
    for title, value, note, source in view.kpis:
        card = kpi_card_html(title, value, note)
        if source != "llm":
            card = card.replace('<div class="kpi-title">', f'<div class="kpi-title"><span class="badge">기본값</span> ', 1)
        parts.append(card)
    parts.append("</div>")

    summary_badge = "" if view.summary_source == "llm" else f'<span class="badge">{FALLBACK_BADGE}</span>'
    summary_html = "<br>".join(_esc(line) for line in view.summary_lines)
    parts.append(f'<div class="note"><b>해설 (로컬 LLM, 코드가 계산한 숫자만 사용)</b>{summary_badge}<br>{summary_html}</div>')

    parts.append('<div class="charts">')
    for chart in view.charts:
        parts.append(_chart_card(chart))
    parts.append("</div>")

    parts.append("<h2>튀는 날 (코드 판정: 같은 요일 앞뒤 4주 중앙값과 비교)</h2>")
    parts.append(_anomaly_table(view.anomalies))
    parts.append("<h2>열 역할</h2>")
    parts.append(_roles_table(view.roles))
    parts.append('<p class="caption">LLM은 열 역할·차트 설계·해설만 판단했고, 집계·검증·이상 판정·그림은 모두 코드가 했습니다.</p>')
    return html_page(view.title, "".join(parts), subtitle=view.subtitle)


def _chart_card(chart: ChartView) -> str:
    if chart.chart_type == "line":
        svg = line_chart_svg(
            chart.labels, chart.series, title=chart.title, highlight=chart.highlight, highlight_label=chart.highlight_label
        )
        svg = _add_markers(svg, chart)
    else:
        svg = bar_chart_svg(chart.bar_items, title=chart.title, value_format="{:,.1f}" if _has_fraction(chart.bar_items) else "{:,.0f}")
    badge = f'<span class="badge">기본값</span>' if chart.source != "llm" else ""
    note = f" · {_esc(chart.note)}" if chart.note else ""
    return f'<div class="card">{svg}<div class="caption">{badge}{_esc(chart.caption)}{note}</div></div>'


def _add_markers(svg: str, chart: ChartView) -> str:
    """Draw red/blue dots on flagged days using the same geometry as core line_chart_svg."""
    values = [value for series in chart.series.values() for value in series if value is not None]
    if not chart.markers or not values or not chart.labels:
        return svg
    plot_width = LINE_WIDTH - LINE_LEFT - LINE_RIGHT
    plot_height = LINE_HEIGHT - LINE_TOP - LINE_BOTTOM
    low = min(0.0, min(values))
    high = max(values) or 1.0
    span = (high - low) or 1.0
    step = plot_width / max(1, len(chart.labels) - 1)
    dots = []
    for index, value, direction in chart.markers:
        x = LINE_LEFT + index * step
        y = LINE_TOP + plot_height - (value - low) / span * plot_height
        color = "#b91c1c" if direction == "up" else "#1d4ed8"
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="none" stroke="{color}" stroke-width="2"/>')
    return svg.replace("</svg>", "".join(dots) + "</svg>")


def _anomaly_table(anomalies: list[dict[str, Any]]) -> str:
    if not anomalies:
        return '<p class="caption">튀는 날이 없습니다.</p>'
    rows = ["<table><tr><th>날짜</th><th>차트</th><th>계열</th><th>값</th><th>평소</th><th>변화</th><th>강도(z)</th></tr>"]
    for record in sorted(anomalies, key=lambda item: abs(item["z"]), reverse=True):
        when = record["date"] if record["kind"] == "day" else f"{record['start']} ~ {record['end']} (7일 평균)"
        css = "flag-up" if record["direction"] == "up" else "flag-down"
        drawn = "" if record.get("drawn", True) else " (차트에 안 그린 계열)"
        rows.append(
            f"<tr><td>{_esc(when)}</td><td>{_esc(record['chart_title'])}</td><td>{_esc(record['series'])}{drawn}</td>"
            f"<td>{_esc(format_number(record['value']))}</td><td>{_esc(format_number(record['baseline']))}</td>"
            f'<td class="{css}">{record["change_percent"]:+.1f}%</td><td>{record["z"]:+.1f}</td></tr>'
        )
    rows.append("</table>")
    return "".join(rows)


def _roles_table(roles: list[tuple[str, str, str, str]]) -> str:
    rows = ["<table><tr><th>표</th><th>열</th><th>역할</th><th>출처</th></tr>"]
    for table_name, column_name, role, source in roles:
        source_text = "LLM" if source == "llm" else FALLBACK_BADGE
        rows.append(f"<tr><td>{_esc(table_name)}</td><td>{_esc(column_name)}</td><td>{_esc(role)}</td><td>{_esc(source_text)}</td></tr>")
    rows.append("</table>")
    return "".join(rows)


def _has_fraction(items: list[tuple[str, float]]) -> bool:
    return any(isinstance(value, float) and not float(value).is_integer() for _, value in items)


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)
