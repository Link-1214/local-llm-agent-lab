"""
Local LLM Lab - SVG Charts and HTML Page

역할:
- 외부 라이브러리·인터넷 없이 열리는 차트를 Python이 SVG 문자열로 직접 만든다(D-006).
- 선 차트(여러 계열, 구간 강조), 가로 막대 차트, KPI 카드, 한 장짜리 HTML 페이지.

주의:
- 글자는 모두 html.escape를 거친다. 데이터 값이 그대로 HTML에 들어가지 않게 한다.
- 앱마다 꾸밈이 더 필요하면 앱 폴더에서 이 함수를 감싸 쓴다. 여기서는 공통 최소한만 둔다.
"""

from __future__ import annotations

import html
from collections.abc import Sequence

PALETTE = ("#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#4b5563")
FONT = "'Malgun Gothic','Apple SD Gothic Neo','Noto Sans KR',sans-serif"


def line_chart_svg(
    labels: Sequence[str],
    series: dict[str, Sequence[float | None]],
    *,
    title: str,
    width: int = 720,
    height: int = 260,
    highlight: tuple[int, int] | None = None,
    highlight_label: str = "",
) -> str:
    """Return an SVG line chart; highlight=(first_index, last_index) shades a range of labels."""
    left, right, top, bottom = 56, 16, 34, 40
    plot_width = width - left - right
    plot_height = height - top - bottom
    all_values = [value for values in series.values() for value in values if value is not None]
    if not labels or not all_values:
        return _empty_svg(title, width, height)
    low = min(0.0, min(all_values))
    high = max(all_values) or 1.0
    span = (high - low) or 1.0
    step = plot_width / max(1, len(labels) - 1)

    def x_at(index: int) -> float:
        return left + index * step

    def y_at(value: float) -> float:
        return top + plot_height - (value - low) / span * plot_height

    parts = [_svg_open(width, height), _title(title, left)]
    if highlight:
        first, last = highlight
        x1, x2 = x_at(first) - step / 2, x_at(last) + step / 2
        parts.append(f'<rect x="{x1:.1f}" y="{top}" width="{max(2.0, x2 - x1):.1f}" height="{plot_height}" fill="#fde68a" opacity="0.6"/>')
        if highlight_label:
            parts.append(f'<text x="{x1:.1f}" y="{top + 12}" font-size="11" fill="#92400e">{_esc(highlight_label)}</text>')
    parts.extend(_y_axis(low, high, left, top, plot_width, plot_height, y_at))
    for index in _tick_indexes(len(labels), 8):
        parts.append(
            f'<text x="{x_at(index):.1f}" y="{height - 14}" font-size="10" fill="#6b7280" text-anchor="middle">{_esc(labels[index])}</text>'
        )
    for series_index, (name, values) in enumerate(series.items()):
        color = PALETTE[series_index % len(PALETTE)]
        points = " ".join(f"{x_at(index):.1f},{y_at(value):.1f}" for index, value in enumerate(values) if value is not None)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.8"/>')
        legend_x = left + 8 + series_index * 140
        parts.append(f'<rect x="{legend_x}" y="{height - 30}" width="10" height="3" fill="{color}"/>')
        parts.append(f'<text x="{legend_x + 14}" y="{height - 26}" font-size="10" fill="#374151">{_esc(name)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def bar_chart_svg(
    items: Sequence[tuple[str, float]], *, title: str, width: int = 720, bar_height: int = 20, value_format: str = "{:,.0f}"
) -> str:
    """Return a horizontal bar chart SVG for (label, value) pairs in the given order."""
    if not items:
        return _empty_svg(title, width, 120)
    left, right, top = 140, 70, 34
    height = top + len(items) * (bar_height + 6) + 12
    high = max(value for _, value in items) or 1.0
    plot_width = width - left - right
    parts = [_svg_open(width, height), _title(title, 12)]
    for index, (label, value) in enumerate(items):
        y = top + index * (bar_height + 6)
        bar_width = max(1.0, value / high * plot_width) if value > 0 else 1.0
        parts.append(f'<text x="{left - 8}" y="{y + bar_height * 0.7:.1f}" font-size="11" fill="#374151" text-anchor="end">{_esc(label)[:20]}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{bar_width:.1f}" height="{bar_height}" fill="{PALETTE[0]}" rx="2"/>')
        parts.append(f'<text x="{left + bar_width + 6:.1f}" y="{y + bar_height * 0.7:.1f}" font-size="11" fill="#111827">{_esc(value_format.format(value))}</text>')
    parts.append("</svg>")
    return "".join(parts)


def kpi_card_html(title: str, value: str, note: str = "") -> str:
    """Return one KPI card as HTML."""
    note_html = f'<div class="kpi-note">{_esc(note)}</div>' if note else ""
    return f'<div class="kpi"><div class="kpi-title">{_esc(title)}</div><div class="kpi-value">{_esc(value)}</div>{note_html}</div>'


def html_page(title: str, body_html: str, *, subtitle: str = "") -> str:
    """Return a standalone HTML page with minimal shared styling."""
    subtitle_html = f'<p class="subtitle">{_esc(subtitle)}</p>' if subtitle else ""
    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>{_esc(title)}</title>
<style>
body {{ font-family: {FONT}; margin: 24px auto; max-width: 1520px; padding: 0 16px; color: #111827; background: #f9fafb; }}
h1 {{ font-size: 22px; margin: 0 0 4px; }} .subtitle {{ color: #6b7280; margin: 0 0 16px; font-size: 13px; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 16px; }}
.kpi {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px 14px; }}
.kpi-title {{ font-size: 12px; color: #6b7280; }} .kpi-value {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
.kpi-note {{ font-size: 11px; color: #9ca3af; margin-top: 2px; }}
.charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(720px, 1fr)); gap: 12px; }}
.card {{ background: #fff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 8px; }}
.note {{ background: #fff; border-left: 4px solid #2563eb; padding: 10px 14px; margin: 12px 0; font-size: 14px; line-height: 1.6; }}
table {{ border-collapse: collapse; font-size: 12px; }} td, th {{ border: 1px solid #e5e7eb; padding: 4px 8px; }}
</style></head><body><h1>{_esc(title)}</h1>{subtitle_html}{body_html}</body></html>
"""


def _svg_open(width: int, height: int) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" font-family="{FONT}">'


def _title(title: str, x: int) -> str:
    return f'<text x="{x}" y="20" font-size="13" font-weight="700" fill="#111827">{_esc(title)}</text>'


def _y_axis(low: float, high: float, left: int, top: int, plot_width: int, plot_height: int, y_at: object) -> list[str]:
    parts = []
    for tick_index in range(5):
        value = low + (high - low) * tick_index / 4
        y = y_at(value)  # type: ignore[operator]
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{left - 6}" y="{y + 3:.1f}" font-size="10" fill="#6b7280" text-anchor="end">{_esc(_short_number(value))}</text>')
    return parts


def _tick_indexes(count: int, max_ticks: int) -> list[int]:
    if count <= max_ticks:
        return list(range(count))
    step = (count - 1) / (max_ticks - 1)
    return sorted({round(step * index) for index in range(max_ticks)})


def _short_number(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.1f}k"
    return f"{value:.0f}" if abs(value) >= 10 else f"{value:.1f}"


def _empty_svg(title: str, width: int, height: int) -> str:
    return f'{_svg_open(width, height)}{_title(title, 12)}<text x="12" y="{height / 2:.0f}" font-size="12" fill="#9ca3af">데이터 없음</text></svg>'


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)
