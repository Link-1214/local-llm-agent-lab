"""
Local LLM Lab - Forecast Outputs

역할:
- result 딕셔너리로 forecast.csv(날짜, 방법 예측, LLM 직접 예측)와 forecast.html을 쓴다.
- HTML: 최근 8주 실제값·검증 구간 예측·앞으로의 예측 선 차트, 후보별 검증 오차 표, LLM 판단과 설명 3줄.

중요 정책:
- 계산은 하지 않는다. pipeline.py가 만든 숫자를 보여 주기만 한다.
- HTML에는 score.py가 채점 결과를 끼워 넣을 자리(HOLDOUT_START ~ HOLDOUT_END)를 남긴다.
"""

from __future__ import annotations

import csv
import html
from pathlib import Path
from typing import Any

from llm_lab.core.charts import html_page, line_chart_svg

HOLDOUT_START = "<!--holdout-score-start-->"
HOLDOUT_END = "<!--holdout-score-end-->"
HOLDOUT_PLACEHOLDER = (
    f'{HOLDOUT_START}<div class="note">숨겨 둔 실제값과의 채점은 아직 하지 않았습니다. '
    "<code>python -m llm_lab.apps.forecast.score &lt;실행 폴더&gt; &lt;데이터 폴더&gt;</code>를 실행하면 여기에 표시됩니다.</div>"
    f"{HOLDOUT_END}"
)


def write_forecast_csv(path: Path, result: dict[str, Any]) -> None:
    """Write date, method_forecast and llm_direct_forecast rows (blank when the LLM failed)."""
    forecast = result["forecast"]
    direct_values = forecast["llm_direct"] or [None] * len(forecast["dates"])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "method_forecast", "llm_direct_forecast"])
        for day, method_value, direct_value in zip(forecast["dates"], forecast["method"], direct_values):
            writer.writerow([day, f"{method_value:.1f}", "" if direct_value is None else f"{direct_value:.0f}"])


def write_forecast_html(path: Path, result: dict[str, Any]) -> None:
    """Write the one-page forecast report."""
    target = result["target"]
    chosen = result["chosen"]
    backtest = result["backtest"]
    forecast = result["forecast"]
    target_text = f"'{target['measure']}' 합계" if target["measure"] else "행 수"

    body = [
        f'<div class="note">{_lines_html(result["explanation"]["lines"])}'
        f'{_flag("LLM 설명이 검증을 통과하지 못해 프로그램이 대신 쓴 설명입니다.") if result["explanation"]["fallback"] else ""}</div>',
        f'<div class="card">{_chart_svg(result)}</div>',
        "<h2>후보 방법별 검증 오차 (최근 14일, 낮을수록 좋음)</h2>",
        _error_table(result),
        f"<p>검증 구간 {backtest['first_day']} ~ {backtest['last_day']}. 앞부분만으로 맞춘 뒤 이 구간을 한 번에 예측해 비교했습니다(단일 분할). "
        "고르는 것은 LLM이 아니라 이 표의 MAPE입니다.</p>",
        "<h2>LLM 판단</h2>",
        _judgement_html(result),
        "<h2>숨겨 둔 실제값과 비교 (채점)</h2>",
        HOLDOUT_PLACEHOLDER,
        "<h2>예측값</h2>",
        _forecast_table(forecast),
        "<h2>실행 기록</h2>",
        _run_html(result.get("run") or {}),
    ]
    subtitle = (
        f"{result['dataset']} · 표 {target['table']}의 하루 {target_text} · 모델 {result['model']} · "
        f"선택 {chosen['label']} · {len(forecast['dates'])}일 예측"
    )
    page = html_page("예측 결과", "\n".join(body), subtitle=subtitle)
    path.write_text(page, encoding="utf-8")


def _chart_svg(result: dict[str, Any]) -> str:
    tail = result["history_tail"]
    backtest = result["backtest"]
    forecast = result["forecast"]
    history_count = len(tail["dates"])
    horizon = len(forecast["dates"])
    labels = [day[5:] for day in tail["dates"] + forecast["dates"]]
    backtest_count = backtest["days"]
    chosen_forecast = next((item["forecast"] for item in backtest["candidates"] if item["label"] == result["chosen"]["label"]), [])
    direct_backtest = backtest["llm_direct"]["values"] or []

    def placed(values: list[float], start: int) -> list[float | None]:
        padded: list[float | None] = [None] * (history_count + horizon)
        for offset, value in enumerate(values):
            padded[start + offset] = value
        return padded

    series = {
        "실제": placed(tail["values"], 0),
        "검증: 고른 방법": placed(chosen_forecast, history_count - backtest_count),
        "검증: LLM 직접": placed(direct_backtest, history_count - backtest_count),
        "예측: 고른 방법": placed(forecast["method"], history_count),
        "예측: LLM 직접": placed(forecast["llm_direct"] or [], history_count),
    }
    return line_chart_svg(
        labels,
        series,
        title="최근 8주 실제값, 최근 14일 검증, 앞으로의 예측",
        width=1100,
        height=320,
        highlight=(history_count, history_count + horizon - 1),
        highlight_label="예측 구간",
    )


def _error_table(result: dict[str, Any]) -> str:
    backtest = result["backtest"]
    chosen_label = result["chosen"]["label"]
    rows = ["<table><tr><th>방법</th><th>MAPE(%)</th><th>MAE</th><th>비고</th></tr>"]
    for item in backtest["candidates"]:
        note = "선택" if item["label"] == chosen_label else (f"실행 실패: {item['error']}" if item["error"] else "")
        rows.append(_row(item["label"], item["mape"], item["mae"], note, bold=item["label"] == chosen_label))
    baseline = backtest["baseline_seasonal_naive"]
    rows.append(_row("기준선: seasonal_naive (7일 전 값 반복)", baseline["mape"], baseline["mae"], "비교용, 선택 대상 아님"))
    direct = backtest["llm_direct"]
    direct_note = "LLM이 숫자를 직접 씀(비교 시연)" if direct["ok"] else "LLM 직접 예측 실패: " + "; ".join(direct["issues"])
    rows.append(_row("LLM 직접 예측", direct["mape"], direct["mae"], direct_note))
    rows.append("</table>")
    return "".join(rows)


def _judgement_html(result: dict[str, Any]) -> str:
    target = result["target"]
    judgement = result["llm_judgement"]
    chosen = result["chosen"]
    items = [
        f"예측 대상: 표 <b>{_esc(target['table'])}</b>, 날짜 열 <b>{_esc(target['date_column'])}</b>"
        + (f", 합계 열 <b>{_esc(target['measure'])}</b>" if target["measure"] else "")
        + f" (시도 {target['attempts']}회)"
        + (_flag("LLM이 끝내 못 골라 프로그램이 골랐습니다.") if target["fallback"] else ""),
        f"요일 주기: {_esc(_yes_no(judgement['weekly_pattern']))}, 추세: {_esc(judgement['trend'])}, "
        f"이상한 날 맞춤에서 제외: {_esc(_yes_no(judgement['exclude_anomalies']))} (실제로 바꾼 날 {chosen['replaced_anomaly_days']}일)",
        "LLM이 꼽은 후보(좋은 순서): " + _esc(", ".join(_candidate_text(item) for item in judgement["llm_candidates"]) or "없음")
        + f" (시도 {judgement['attempts']}회)"
        + (_flag("유효한 후보가 2개 미만이라 프로그램 기본 후보를 보탰습니다.") if judgement["fallback"] else ""),
        f"LLM의 근거: {_esc(judgement['reason'])}",
        f"LLM 1순위 {_esc(chosen['llm_favourite'] or '없음')} → 코드가 고른 방법 {_esc(chosen['label'])}"
        + (" (일치)" if chosen["llm_favourite_won"] else " (불일치: 검증 오차로 결정)"),
    ]
    if judgement.get("ignored_params"):
        items.append("메뉴에 없는 설정이라 버린 것: " + _esc(", ".join(judgement["ignored_params"])))
    if judgement["issues"]:
        items.append("마지막 검증에서 남은 문제: " + _esc("; ".join(judgement["issues"])))
    return "<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>"


def _forecast_table(forecast: dict[str, Any]) -> str:
    direct_values = forecast["llm_direct"] or [None] * len(forecast["dates"])
    rows = ["<table><tr><th>날짜</th><th>고른 방법</th><th>LLM 직접</th></tr>"]
    for day, method_value, direct_value in zip(forecast["dates"], forecast["method"], direct_values):
        direct_text = "-" if direct_value is None else f"{direct_value:,.0f}"
        rows.append(f"<tr><td>{_esc(day)}</td><td>{method_value:,.1f}</td><td>{direct_text}</td></tr>")
    rows.append("</table>")
    return "".join(rows)


def _run_html(run: dict[str, Any]) -> str:
    if not run:
        return ""
    return (
        f"<p>전체 {run.get('total_seconds')}초, 그중 LLM {run.get('llm_seconds')}초, LLM 호출 {run.get('llm_calls')}회, "
        f"입력 토큰 {run.get('prompt_tokens')}, 답 토큰 {run.get('predicted_tokens')}</p>"
    )


def _row(label: str, mape_value: float | None, mae_value: float | None, note: str, *, bold: bool = False) -> str:
    mape_text = "-" if mape_value is None else f"{mape_value:.1f}"
    mae_text = "-" if mae_value is None else f"{mae_value:,.1f}"
    label_html = f"<b>{_esc(label)}</b>" if bold else _esc(label)
    return f"<tr><td>{label_html}</td><td>{mape_text}</td><td>{mae_text}</td><td>{_esc(note)}</td></tr>"


def _candidate_text(item: dict[str, Any]) -> str:
    params = item.get("params") or {}
    inner = ", ".join(f"{name}={value}" for name, value in params.items()) if isinstance(params, dict) else str(params)
    return f"{item.get('method')}({inner})" if inner else str(item.get("method"))


def _lines_html(lines: list[str]) -> str:
    return "<br>".join(_esc(line) for line in lines)


def _flag(text: str) -> str:
    return f' <span style="color:#b45309">[{_esc(text)}]</span>'


def _yes_no(value: bool | None) -> str:
    if value is None:
        return "판단 없음"
    return "예" if value else "아니오"


def _esc(text: object) -> str:
    return html.escape(str(text), quote=True)
