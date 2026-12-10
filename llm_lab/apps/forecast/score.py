"""
Local LLM Lab - Forecast Scoring

역할:
- 예측 앱 실행 결과(run 폴더의 result.json, forecast.csv)를 숨겨 둔 실제값(answer_key.json의 forecast.daily_rows)과 비교한다(D-008).
- 세 가지를 같은 방식(MAPE, MAE)으로 잰다: 고른 방법, LLM 직접 예측, 기준선 seasonal_naive(7일 전 값 반복).
- 결과를 score.json으로 남기고 forecast.html의 채점 자리에 표와 차트를 끼워 넣는다.

중요 정책:
- answer/ 폴더를 읽는 것은 이 모듈과 시험뿐이다. 앱(pipeline.py)은 읽지 않는다(D-003).
- 정답지는 행 수만 있으므로 합계 모드(measure) 실행은 채점하지 않고 그 이유를 돌려준다.
- 기준선은 앱의 선택과 상관없이 정답지가 가리키는 표의 입력 데이터로 만든다. LLM이 표를 잘못 골라도 기준선은 공정하다.

쓰는 법:
    python -m llm_lab.apps.forecast.score runs/<실행 폴더> data/cs_tickets
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from llm_lab.apps.forecast.methods import ForecastError, seasonal_naive
from llm_lab.apps.forecast.report import HOLDOUT_END, HOLDOUT_START
from llm_lab.apps.forecast.series import build_daily_series, mae, mape_percent
from llm_lab.core.agent import write_json
from llm_lab.core.charts import line_chart_svg
from llm_lab.core.table import date_column_candidates, load_input_folder
from llm_lab.errors import LabError


def score_run(run_dir: Path, dataset_dir: Path) -> dict[str, Any]:
    """Return holdout MAPE/MAE of the chosen method, the LLM's direct numbers and a seasonal-naive baseline."""
    result = _read_json(run_dir / "result.json")
    answer_key = _read_json(dataset_dir / "answer" / "answer_key.json")
    forecast_key = answer_key.get("forecast")
    if not forecast_key:
        raise ForecastError("이 데이터에는 예측 정답(forecast)이 없어 채점할 수 없습니다.")
    actual_by_date = {row["date"]: float(row["rows"]) for row in forecast_key["daily_rows"]}
    target = result["target"]
    base: dict[str, Any] = {
        "dataset": result.get("dataset"),
        "model": result.get("model"),
        "run_dir": str(run_dir),
        "answer_table": forecast_key["table"],
        "target_table": target["table"],
        "target_matches_answer": target["table"] == forecast_key["table"] and not target.get("measure"),
    }
    if target.get("measure"):
        return {**base, "scored": False, "reason": "정답지는 하루 행 수만 있어 합계 예측은 채점하지 않습니다."}

    forecast_rows = _read_forecast_csv(run_dir / "forecast.csv")
    baseline_by_date = _baseline_forecast(dataset_dir, forecast_key["table"], len(actual_by_date))
    scored_dates = [day for day in forecast_rows if day in actual_by_date]
    if not scored_dates:
        raise ForecastError("예측 날짜와 정답 날짜가 하나도 겹치지 않습니다.", detail=f"forecast={list(forecast_rows)[:3]}")
    actual = [actual_by_date[day] for day in scored_dates]
    method_values = [forecast_rows[day][0] for day in scored_dates]
    direct_values = [forecast_rows[day][1] for day in scored_dates]
    direct_ok = all(value is not None for value in direct_values)
    baseline_values = [baseline_by_date.get(day) for day in scored_dates]
    baseline_ok = all(value is not None for value in baseline_values)
    return {
        **base,
        "scored": True,
        "days_scored": len(scored_dates),
        "method": {"label": result["chosen"]["label"], "mape": mape_percent(actual, method_values), "mae": mae(actual, method_values)},
        "llm_direct": {
            "ok": direct_ok,
            "mape": mape_percent(actual, direct_values) if direct_ok else None,
            "mae": mae(actual, direct_values) if direct_ok else None,
        },
        "seasonal_naive": {
            "mape": mape_percent(actual, baseline_values) if baseline_ok else None,
            "mae": mae(actual, baseline_values) if baseline_ok else None,
        },
        "daily": [
            {"date": day, "actual": real, "method": method_value, "llm_direct": direct_value, "seasonal_naive": baseline_value}
            for day, real, method_value, direct_value, baseline_value in zip(scored_dates, actual, method_values, direct_values, baseline_values)
        ],
    }


def write_score(run_dir: Path, score: dict[str, Any]) -> None:
    """Save score.json and replace the holdout placeholder in forecast.html with the score table."""
    write_json(run_dir / "score.json", score)
    html_path = run_dir / "forecast.html"
    if not html_path.exists():
        return
    page = html_path.read_text(encoding="utf-8")
    start, end = page.find(HOLDOUT_START), page.find(HOLDOUT_END)
    if start < 0 or end < 0:
        return
    page = page[:start] + HOLDOUT_START + _score_html(score) + page[end:]
    html_path.write_text(page, encoding="utf-8")


def _score_html(score: dict[str, Any]) -> str:
    if not score.get("scored"):
        return f'<div class="note">{html.escape(str(score.get("reason")))}</div>'
    warning = "" if score["target_matches_answer"] else (
        f'<p style="color:#b45309">주의: 정답지의 표는 {html.escape(str(score["answer_table"]))}인데 이 실행은 {html.escape(str(score["target_table"]))}을 예측했습니다.</p>'
    )
    rows = ["<table><tr><th>예측</th><th>MAPE(%)</th><th>MAE</th></tr>"]
    for label, item in (
        (f"고른 방법: {score['method']['label']}", score["method"]),
        ("LLM 직접 예측", score["llm_direct"]),
        ("기준선: seasonal_naive", score["seasonal_naive"]),
    ):
        mape_text = "-" if item.get("mape") is None else f"{item['mape']:.1f}"
        mae_text = "-" if item.get("mae") is None else f"{item['mae']:,.1f}"
        rows.append(f"<tr><td>{html.escape(label)}</td><td>{mape_text}</td><td>{mae_text}</td></tr>")
    rows.append("</table>")
    daily = score["daily"]
    chart = line_chart_svg(
        [item["date"][5:] for item in daily],
        {
            "실제(숨겨 둔 값)": [item["actual"] for item in daily],
            "고른 방법": [item["method"] for item in daily],
            "LLM 직접": [item["llm_direct"] for item in daily],
            "seasonal_naive": [item["seasonal_naive"] for item in daily],
        },
        title=f"숨겨 둔 {score['days_scored']}일: 실제값과 예측",
        width=1100,
        height=280,
    )
    return f"{warning}{''.join(rows)}<div class=\"card\">{chart}</div>"


def _baseline_forecast(dataset_dir: Path, table_name: str, horizon: int) -> dict[str, float]:
    tables = load_input_folder(dataset_dir)
    table = tables.get(table_name)
    if table is None:
        return {}
    candidates = date_column_candidates(table)
    if not candidates:
        return {}
    series = build_daily_series(table, candidates[0])
    values = seasonal_naive(series.values, horizon)
    return {(series.dates[-1] + timedelta(days=offset + 1)).isoformat(): value for offset, value in enumerate(values)}


def _read_forecast_csv(path: Path) -> dict[str, tuple[float, float | None]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as error:
        raise ForecastError(f"예측 파일을 읽을 수 없습니다: {path.name}", detail=str(error)) from error
    parsed: dict[str, tuple[float, float | None]] = {}
    for row in rows:
        day = date.fromisoformat(row["date"]).isoformat()
        direct_text = (row.get("llm_direct_forecast") or "").strip()
        parsed[day] = (float(row["method_forecast"]), float(direct_text) if direct_text else None)
    return parsed


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ForecastError(f"파일을 읽을 수 없습니다: {path}", detail=str(error)) from error


def main(argv: list[str] | None = None) -> int:
    """Score one run folder against a dataset's answer key and print the three errors."""
    parser = argparse.ArgumentParser(prog="python -m llm_lab.apps.forecast.score", description="예측 실행 결과를 숨겨 둔 실제값과 비교합니다.")
    parser.add_argument("run_dir", type=Path, help="runs/ 아래 예측 실행 폴더")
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
    if not score["scored"]:
        print(score["reason"])
        return 0
    print(f"채점 {score['days_scored']}일 ({score['dataset']}, {score['model']})")
    for label, item in (("고른 방법 " + score["method"]["label"], score["method"]), ("LLM 직접", score["llm_direct"]), ("seasonal_naive", score["seasonal_naive"])):
        print(f"  {label}: MAPE {item.get('mape')}%, MAE {item.get('mae')}")
    if not score["target_matches_answer"]:
        print(f"  주의: 정답 표 {score['answer_table']}, 예측한 표 {score['target_table']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
