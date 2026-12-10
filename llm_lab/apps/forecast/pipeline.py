"""
Local LLM Lab - Forecast Pipeline

역할:
- 예측 앱 한 번 실행의 전체 순서를 묶는다(D-008).
  입력 읽기 → [LLM] 표·날짜 열 고르기 → 일별 시계열·숫자 요약 → [LLM] 후보 방법 고르기
  → 코드가 최근 14일로 검증해 최선 방법 선택 → 예측 → [LLM] 직접 예측(비교 시연, 검증 구간·예측 구간)
  → [LLM] 설명 3줄 → forecast.csv, forecast.html, result.json

중요 정책:
- answer/ 폴더는 읽지 않는다(D-003). 숨겨 둔 실제값과의 채점은 score.py가 따로 한다.
- LLM은 후보를 "주장"만 한다. 무엇으로 예측할지는 검증 오차로 코드가 정한다(D-004).
- llm 인자는 chat()만 있으면 되므로 시험에서는 가짜 LLM을 넣는다.

주의:
- result.json의 키는 score.py가 읽는다. 키를 바꾸면 score.py와 tests/test_forecast.py를 함께 고친다.
"""

from __future__ import annotations

import statistics
from datetime import timedelta
from pathlib import Path
from typing import Any

from llm_lab.apps.forecast.backtest import BACKTEST_DAYS, Candidate, backtest_candidates, fit_values, pick_best
from llm_lab.apps.forecast.methods import ForecastError, forecast_values
from llm_lab.apps.forecast.report import write_forecast_csv, write_forecast_html
from llm_lab.apps.forecast.series import build_daily_series, find_anomalies, mae, mape_percent, summarize_series, summary_text
from llm_lab.apps.forecast.steps import (
    MIN_SERIES_DAYS,
    NUMBER_PATTERN,
    choose_methods,
    choose_target,
    direct_forecast,
    explain_result,
)
from llm_lab.core.agent import RunLog, write_json
from llm_lab.core.llm import LocalLLM
from llm_lab.core.table import load_input_folder, profile_dataset

BASELINE = Candidate("seasonal_naive", {})


def run_forecast(
    dataset_dir: Path, *, llm: LocalLLM, log: RunLog, horizon: int = 14, allow_measure: bool = False
) -> dict[str, Any]:
    """Run the forecasting agent end to end and write its outputs into log.dir."""
    if not 1 <= horizon <= 60:
        raise ForecastError("예측 기간은 1~60일로 정해 주세요.", detail=f"horizon={horizon}")
    tables = load_input_folder(dataset_dir)
    profile = profile_dataset(tables)
    log.record("input", tables={name: len(table.rows) for name, table in tables.items()})

    target = choose_target(llm, log, tables, profile, allow_measure=allow_measure)
    series = build_daily_series(tables[target.table], target.date_column, target.measure)
    if len(series.values) < MIN_SERIES_DAYS:
        raise ForecastError(f"예측하려면 {MIN_SERIES_DAYS}일 이상의 기록이 필요합니다(지금 {len(series.values)}일).")
    anomalies = find_anomalies(series.values, series.dates)
    summary = summarize_series(series, anomalies)
    summary_prompt = summary_text(series, summary)
    log.record("series", days=len(series.values), unparsed_rows=series.unparsed_rows, summary=summary_prompt)

    training_length = len(series.values) - BACKTEST_DAYS
    choice = choose_methods(llm, log, summary_prompt, history_length=training_length)
    scores = backtest_candidates(series.values, choice.candidates, exclude_anomalies=choice.exclude_anomalies)
    best = pick_best(scores)
    baseline_score = backtest_candidates(series.values, [BASELINE], exclude_anomalies=False)[0]
    log.record(
        "backtest",
        scores=[{"candidate": score.candidate.label, "mape": score.mape, "mae": score.mae, "error": score.error} for score in scores],
        best=best.candidate.label,
    )

    fitting_values, replaced_days = fit_values(series.values, exclude_anomalies=choice.exclude_anomalies)
    method_forecast = forecast_values(best.candidate.method, best.candidate.params, fitting_values, horizon)
    forecast_dates = [series.dates[-1] + timedelta(days=offset) for offset in range(1, horizon + 1)]

    backtest_dates = series.dates[-BACKTEST_DAYS:]
    backtest_actual = series.values[-BACKTEST_DAYS:]
    direct_backtest = direct_forecast(
        llm, log, series.dates[:-BACKTEST_DAYS], series.values[:-BACKTEST_DAYS], backtest_dates, step="direct_backtest"
    )
    direct_future = direct_forecast(llm, log, series.dates, series.values, forecast_dates, step="direct_forecast")
    direct_backtest_mape = mape_percent(backtest_actual, direct_backtest.values) if direct_backtest.values else None
    direct_backtest_mae = mae(backtest_actual, direct_backtest.values) if direct_backtest.values else None

    favourite = choice.candidates[0] if choice.candidates and not choice.fallback else None
    facts = _explanation_facts(
        best_label=best.candidate.label,
        best_mape=best.mape,
        baseline_mape=baseline_score.mape,
        direct_mape=direct_backtest_mape,
        favourite_label=favourite.label if favourite else None,
        horizon=horizon,
        forecast_mean=statistics.fmean(method_forecast),
        recent_mean=statistics.fmean(series.values[-BACKTEST_DAYS:]),
        replaced_days=replaced_days,
    )
    allowed_numbers = [float(text.replace(",", "")) for value in facts.values() for text in NUMBER_PATTERN.findall(str(value))]
    explanation = explain_result(llm, log, facts, allowed_numbers)

    result: dict[str, Any] = {
        "app": "forecast",
        "dataset": log.dataset_name,
        "model": log.model_name,
        "target": {
            "table": series.table,
            "date_column": series.date_column,
            "measure": series.measure,
            "kind": "sum" if series.measure else "rows",
            "llm_ok": target.ok,
            "attempts": target.attempts,
            "fallback": target.fallback,
            "issues": target.issues,
        },
        "series": {
            "first_day": series.dates[0].isoformat(),
            "last_day": series.dates[-1].isoformat(),
            "days": len(series.values),
            "unparsed_rows": series.unparsed_rows,
            "summary_text": summary_prompt,
            "anomalies": [
                {"date": anomaly.day.isoformat(), "value": anomaly.value, "expected": anomaly.expected, "change_percent": anomaly.change_percent}
                for anomaly in anomalies
            ],
        },
        "llm_judgement": {
            "weekly_pattern": choice.weekly_pattern,
            "trend": choice.trend,
            "exclude_anomalies": choice.exclude_anomalies,
            "reason": choice.reason,
            "llm_candidates": choice.llm_candidates,
            "ignored_params": choice.ignored_params,
            "ok": choice.ok,
            "attempts": choice.attempts,
            "fallback": choice.fallback,
            "issues": choice.issues,
        },
        "backtest": {
            "method": "single_split",
            "days": BACKTEST_DAYS,
            "first_day": backtest_dates[0].isoformat(),
            "last_day": backtest_dates[-1].isoformat(),
            "actual": backtest_actual,
            "candidates": [
                {"label": score.candidate.label, "method": score.candidate.method, "params": score.candidate.params,
                 "mape": score.mape, "mae": score.mae, "error": score.error, "forecast": [round(value, 1) for value in score.forecast]}
                for score in scores
            ],
            "baseline_seasonal_naive": {"mape": baseline_score.mape, "mae": baseline_score.mae},
            "llm_direct": {
                "ok": direct_backtest.ok, "mape": direct_backtest_mape, "mae": direct_backtest_mae,
                "values": direct_backtest.values, "issues": direct_backtest.issues,
            },
        },
        "chosen": {
            "label": best.candidate.label,
            "method": best.candidate.method,
            "params": best.candidate.params,
            "backtest_mape": best.mape,
            "backtest_mae": best.mae,
            "llm_favourite": favourite.label if favourite else None,
            "llm_favourite_won": bool(favourite and favourite == best.candidate),
            "replaced_anomaly_days": replaced_days,
        },
        "forecast": {
            "horizon": horizon,
            "dates": [day.isoformat() for day in forecast_dates],
            "method": [round(value, 1) for value in method_forecast],
            "llm_direct": direct_future.values,
            "llm_direct_ok": direct_future.ok,
        },
        "explanation": {"lines": explanation.lines, "ok": explanation.ok, "attempts": explanation.attempts,
                        "fallback": explanation.fallback, "issues": explanation.issues},
        "history_tail": {
            "dates": [day.isoformat() for day in series.dates[-56:]],
            "values": series.values[-56:],
        },
    }
    write_forecast_csv(log.dir / "forecast.csv", result)
    result["run"] = log.summary()
    write_forecast_html(log.dir / "forecast.html", result)
    write_json(log.dir / "result.json", result)
    log.record("run_end", **result["run"])
    return result


def _explanation_facts(
    *,
    best_label: str,
    best_mape: float | None,
    baseline_mape: float | None,
    direct_mape: float | None,
    favourite_label: str | None,
    horizon: int,
    forecast_mean: float,
    recent_mean: float,
    replaced_days: int,
) -> dict[str, Any]:
    # LLM이 차이를 스스로 계산하다 틀리는 일이 실측에서 잦아(2.3%p, 8.5%p 등) 비교 값도 코드가 미리 계산해 준다.
    baseline_gap = round(baseline_mape - best_mape, 2) if best_mape is not None and baseline_mape is not None else "계산 불가"
    change_percent = round(100 * (forecast_mean / recent_mean - 1), 1) if recent_mean else "계산 불가"
    return {
        "고른 방법": best_label,
        "고른 방법 검증 MAPE(%)": best_mape,
        "기준선(7일 전 값 반복) 검증 MAPE(%)": baseline_mape,
        "기준선 MAPE - 고른 방법 MAPE(%p)": baseline_gap,
        "LLM이 숫자를 직접 쓴 예측의 검증 MAPE(%)": direct_mape if direct_mape is not None else "실패",
        "LLM이 1순위로 꼽은 방법": favourite_label or "없음",
        "예측 일수": horizon,
        "예측 하루 평균": round(forecast_mean, 1),
        "최근 14일 하루 평균": round(recent_mean, 1),
        "예측 하루 평균의 최근 14일 대비 변화(%)": change_percent,
        "맞춤에서 같은 요일 중앙값으로 바꾼 이상한 날 수": replaced_days,
    }
