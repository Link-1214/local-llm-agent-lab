"""예측 앱 단위 시험. 표준 라이브러리 unittest와 가짜 LLM만 쓴다(D-006). 실행: `python -m unittest discover -s tests -t .`"""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from llm_lab.apps.forecast.backtest import Candidate, backtest_candidates, pick_best
from llm_lab.apps.forecast.methods import ForecastError, forecast_values, method_menu_text, validate_params
from llm_lab.apps.forecast.pipeline import run_forecast
from llm_lab.apps.forecast.report import HOLDOUT_START
from llm_lab.apps.forecast.score import score_run, write_score
from llm_lab.apps.forecast.series import build_daily_series, clean_anomalies, find_anomalies, mae, mape_percent
from llm_lab.apps.forecast.steps import known_params, valid_candidates, validate_explanation, validate_methods, validate_target
from llm_lab.core.agent import RunLog
from llm_lab.core.llm import LLMReply, LLMTimings
from llm_lab.core.table import Table

WEEKLY_PATTERN = [120.0, 110.0, 100.0, 100.0, 105.0, 55.0, 45.0]
START_DAY = date(2026, 7, 6)  # 월요일
INPUT_DAYS = 70
HOLDOUT_DAYS = 14


def weekly_series(weeks: int, *, growth_per_day: float = 0.0) -> list[float]:
    """Return a Monday-first weekly pattern repeated for the given number of weeks."""
    return [WEEKLY_PATTERN[index % 7] * (1 + growth_per_day * index) for index in range(weeks * 7)]


def daily_count(index: int) -> int:
    """Return the synthetic daily row count used by the fake dataset."""
    return int(WEEKLY_PATTERN[index % 7] // 5)


def make_dataset(root: Path) -> Path:
    """Write a small two-table dataset with a dotted Korean date column and a hidden answer key."""
    dataset_dir = root / "toy_tickets"
    (dataset_dir / "input").mkdir(parents=True)
    (dataset_dir / "answer").mkdir()
    with (dataset_dir / "input" / "tickets.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["접수일시", "티켓번호", "상담원ID", "처리시간_분"])
        ticket_number = 1
        for index in range(INPUT_DAYS):
            day = START_DAY + timedelta(days=index)
            for _ in range(daily_count(index)):
                stamp = datetime(day.year, day.month, day.day, 9, 30).strftime("%Y.%m.%d %H:%M")
                writer.writerow([stamp, ticket_number, 1001 + ticket_number % 5, 12.5])
                ticket_number += 1
    with (dataset_dir / "input" / "agents.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["상담원ID", "팀"])
        for agent_id in range(1001, 1006):
            writer.writerow([agent_id, "1팀"])
    daily_rows = [
        {"date": (START_DAY + timedelta(days=INPUT_DAYS + offset)).isoformat(), "rows": daily_count(INPUT_DAYS + offset)}
        for offset in range(HOLDOUT_DAYS)
    ]
    answer_key = {"forecast": {"table": "tickets", "holdout_days": HOLDOUT_DAYS, "daily_rows": daily_rows}}
    (dataset_dir / "answer" / "answer_key.json").write_text(json.dumps(answer_key), encoding="utf-8")
    return dataset_dir


class FakeLLM:
    """Return scripted JSON replies in order and remember every prompt it was sent."""

    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def chat(self, messages: list[dict[str, str]], **_: Any) -> LLMReply:
        """Pop the next scripted reply as if the server had produced it."""
        self.prompts.append(messages[-1]["content"])
        payload = self.replies.pop(0)
        return LLMReply(text=json.dumps(payload, ensure_ascii=False), data=payload, timings=LLMTimings(wall_seconds=0.01))


GOOD_TARGET = {"table": "tickets", "date_column": "접수일시"}
GOOD_METHODS = {
    "weekly_pattern": True,
    "trend": "없음",
    "exclude_anomalies": False,
    "candidates": [
        {"method": "moving_average", "params": {"k": 7}},
        {"method": "seasonal_naive", "params": {}},
        {"method": "holt_winters", "params": {"alpha": 0.3, "beta": 0.05, "gamma": 0.3}},
    ],
    "reason": "요일 차이가 커서 요일 패턴을 따르는 방법을 넣었습니다.",
}
DIRECT_REPLY = {"values": [20] * HOLDOUT_DAYS}
GOOD_EXPLANATION = {"lines": ["요일 주기를 따르는 방법을 골랐습니다.", "앞으로도 요일별 차이가 이어집니다.", "특이 일정은 따로 반영하세요."]}


class ForecastMethodTests(unittest.TestCase):
    def test_seasonal_naive_repeats_last_week(self) -> None:
        """seasonal_naive should copy the same weekday from the last observed week."""
        history = weekly_series(3)
        self.assertEqual(forecast_values("seasonal_naive", {}, history, 10), WEEKLY_PATTERN + WEEKLY_PATTERN[:3])

    def test_naive_and_moving_average_are_flat(self) -> None:
        """naive should repeat the last value and moving_average the mean of the last k values."""
        history = [10.0, 20.0, 30.0, 40.0]
        self.assertEqual(forecast_values("naive", {}, history, 3), [40.0, 40.0, 40.0])
        self.assertEqual(forecast_values("moving_average", {"k": 2}, history, 2), [35.0, 35.0])

    def test_weekday_profile_recovers_pure_weekly_pattern(self) -> None:
        """Without noise or trend, the weekday profile should reproduce the pattern exactly in phase."""
        history = weekly_series(5)[:-3]  # 마지막 날이 목요일이 되도록 잘라 위상 맞춤을 시험한다
        forecast = forecast_values("weekday_profile_with_trend", {"weeks": 3, "trend": True}, history, 7)
        expected = [WEEKLY_PATTERN[(len(history) + step) % 7] for step in range(7)]
        for got, want in zip(forecast, expected):
            self.assertAlmostEqual(got, want, places=6)

    def test_weekday_profile_trend_follows_growth(self) -> None:
        """With a 1%-per-day growth the trend option should beat the flat profile on the next week."""
        history = weekly_series(6, growth_per_day=0.01)
        actual = [WEEKLY_PATTERN[step % 7] * (1 + 0.01 * (len(history) + step)) for step in range(7)]
        with_trend = forecast_values("weekday_profile_with_trend", {"weeks": 4, "trend": True}, history, 7)
        flat = forecast_values("weekday_profile_with_trend", {"weeks": 4, "trend": False}, history, 7)
        self.assertLess(mape_percent(actual, with_trend), mape_percent(actual, flat))
        self.assertLess(mape_percent(actual, with_trend), 3.0)

    def test_holt_winters_tracks_seasonal_series(self) -> None:
        """Additive Holt-Winters should forecast a clean weekly series within 1% and keep the weekday phase."""
        history = weekly_series(8)[:-2]
        forecast = forecast_values("holt_winters", {"alpha": 0.3, "beta": 0.05, "gamma": 0.3}, history, 14)
        expected = [WEEKLY_PATTERN[(len(history) + step) % 7] for step in range(14)]
        self.assertLess(mape_percent(expected, forecast), 1.0)

    def test_short_history_raises(self) -> None:
        """Methods needing a week or two of data should refuse shorter histories with ForecastError."""
        with self.assertRaises(ForecastError):
            forecast_values("seasonal_naive", {}, [1.0, 2.0, 3.0], 3)
        with self.assertRaises(ForecastError):
            forecast_values("holt_winters", {"alpha": 0.3, "beta": 0.1, "gamma": 0.3}, weekly_series(1), 3)
        with self.assertRaises(ForecastError):
            forecast_values("naive", {}, [5.0], 0)

    def test_negative_forecasts_are_clipped_to_zero(self) -> None:
        """A steeply falling trend should never produce negative row counts."""
        history = [max(0.0, 700 - 25.0 * index) for index in range(28)]
        forecast = forecast_values("weekday_profile_with_trend", {"weeks": 4, "trend": True}, history, 28)
        self.assertTrue(all(value >= 0 for value in forecast))
        self.assertEqual(forecast[-1], 0.0)


class ParamValidationTests(unittest.TestCase):
    def test_valid_settings_pass(self) -> None:
        """Settings inside the safe ranges should produce no issues."""
        self.assertEqual(validate_params("holt_winters", {"alpha": 0.2, "beta": 0.0, "gamma": 0.5}, history_length=60), [])
        self.assertEqual(validate_params("seasonal_naive", {}, history_length=7), [])

    def test_bad_settings_are_reported_in_korean(self) -> None:
        """Missing, out-of-range, wrongly typed and unknown settings should each be named."""
        self.assertIn("k(2~28 정수", validate_params("moving_average", {}, history_length=60)[0])
        self.assertIn("0.05~0.9 사이", validate_params("holt_winters", {"alpha": 1.5, "beta": 0.1, "gamma": 0.3}, history_length=60)[0])
        self.assertIn("정수", validate_params("moving_average", {"k": 3.5}, history_length=60)[0])
        self.assertIn("숫자", validate_params("moving_average", {"k": True}, history_length=60)[0])
        self.assertIn("true 또는 false", validate_params("weekday_profile_with_trend", {"weeks": 4, "trend": "yes"}, history_length=60)[0])
        self.assertIn("'k' 설정이 없습니다", validate_params("naive", {"k": 3}, history_length=60)[0])
        self.assertIn("메뉴에 없습니다", validate_params("arima", {}, history_length=60)[0])

    def test_settings_longer_than_history_are_rejected(self) -> None:
        """weeks=8 needs 56 training days, so 40 days should be rejected with the numbers shown."""
        issues = validate_params("weekday_profile_with_trend", {"weeks": 8, "trend": False}, history_length=40)
        self.assertEqual(len(issues), 1)
        self.assertIn("56일", issues[0])

    def test_method_step_checks_count_and_duplicates(self) -> None:
        """The method step should flag a wrong candidate count and repeated candidates."""
        reply = {"candidates": [{"method": "seasonal_naive", "params": {}}, {"method": "seasonal_naive", "params": {}}]}
        issues = validate_methods(reply, history_length=60)
        self.assertTrue(any("똑같습니다" in issue for issue in issues))
        self.assertTrue(any("2~4개" in issue for issue in validate_methods({"candidates": []}, history_length=60)))

    def test_method_step_drops_settings_the_method_does_not_have(self) -> None:
        """Harmless extra settings (naive with k) should be dropped instead of costing a retry."""
        reply = {
            "candidates": [
                {"method": "naive", "params": {"k": 7}},
                {"method": "seasonal_naive", "params": {"alpha": 0.5}},
            ]
        }
        self.assertEqual(validate_methods(reply, history_length=60), [])
        kept = valid_candidates(reply["candidates"], history_length=60)
        self.assertEqual(kept, [Candidate("naive", {}), Candidate("seasonal_naive", {})])
        self.assertEqual(known_params("naive", {"k": 7}), ({}, ["k"]))

    def test_valid_candidates_keeps_only_runnable_unique_items(self) -> None:
        """Invalid or duplicated candidates should be dropped while order is preserved."""
        raw = [
            {"method": "moving_average", "params": {}},
            {"method": "holt_winters", "params": {"alpha": 0.3, "beta": 0.1, "gamma": 0.3}},
            {"method": "seasonal_naive", "params": {}},
            {"method": "seasonal_naive", "params": {}},
        ]
        kept = valid_candidates(raw, history_length=60)
        self.assertEqual([candidate.method for candidate in kept], ["holt_winters", "seasonal_naive"])

    def test_menu_lists_every_method_with_ranges(self) -> None:
        """The prompt menu should mention every method and its setting ranges."""
        menu = method_menu_text()
        for name in ("naive", "seasonal_naive", "moving_average", "weekday_profile_with_trend", "holt_winters", "0~0.3"):
            self.assertIn(name, menu)


class SeriesTests(unittest.TestCase):
    def test_daily_series_fills_gaps_and_counts_unparsed(self) -> None:
        """Days without rows should become 0 and unparsable dates should be counted, not crash."""
        table = Table(
            name="orders",
            columns=["주문일", "금액"],
            rows=[
                {"주문일": 20260701, "금액": 10},
                {"주문일": 20260701, "금액": 5},
                {"주문일": 20260703, "금액": 7},
                {"주문일": "알수없음", "금액": 1},
            ],
        )
        counted = build_daily_series(table, "주문일")
        self.assertEqual(counted.values, [2.0, 0.0, 1.0])
        self.assertEqual(counted.unparsed_rows, 1)
        self.assertEqual(build_daily_series(table, "주문일", "금액").values, [15.0, 0.0, 7.0])

    def test_series_without_dates_raises(self) -> None:
        """A column with no dates should raise ForecastError instead of returning an empty series."""
        table = Table(name="agents", columns=["팀"], rows=[{"팀": "1팀"}])
        with self.assertRaises(ForecastError):
            build_daily_series(table, "팀")

    def test_anomaly_is_found_and_replaced_by_same_weekday_median(self) -> None:
        """A tripled Tuesday should be flagged and replaced by the median of nearby Tuesdays."""
        values = weekly_series(6)
        values[22] = values[22] * 3
        anomalies = find_anomalies(values)
        self.assertEqual([anomaly.index for anomaly in anomalies], [22])
        self.assertAlmostEqual(clean_anomalies(values, anomalies)[22], WEEKLY_PATTERN[22 % 7])

    def test_errors_skip_zero_actuals(self) -> None:
        """MAPE should skip zero actual days and return None when only zeros remain."""
        self.assertEqual(mape_percent([100.0, 0.0], [90.0, 5.0]), 10.0)
        self.assertIsNone(mape_percent([0.0], [1.0]))
        self.assertEqual(mae([100.0, 0.0], [90.0, 5.0]), 7.5)


class BacktestTests(unittest.TestCase):
    def test_code_picks_lowest_error_candidate(self) -> None:
        """On a weekly series the seasonal method should beat naive regardless of candidate order."""
        values = weekly_series(8)
        scores = backtest_candidates(values, [Candidate("naive"), Candidate("seasonal_naive")], exclude_anomalies=False)
        self.assertEqual(pick_best(scores).candidate.method, "seasonal_naive")
        self.assertEqual(pick_best(scores).mape, 0.0)

    def test_failing_candidate_is_recorded_and_skipped(self) -> None:
        """A candidate that cannot run on the training days should carry an error and never be picked."""
        values = weekly_series(4)
        scores = backtest_candidates(
            values, [Candidate("weekday_profile_with_trend", {"weeks": 8, "trend": False}), Candidate("naive")], exclude_anomalies=True
        )
        self.assertIsNotNone(scores[0].error)
        self.assertEqual(pick_best(scores).candidate.method, "naive")
        with self.assertRaises(ForecastError):
            pick_best(scores[:1])

    def test_too_short_series_raises(self) -> None:
        """A series not longer than the backtest window should raise ForecastError."""
        with self.assertRaises(ForecastError):
            backtest_candidates([1.0] * 14, [Candidate("naive")], exclude_anomalies=False)


class StepValidationTests(unittest.TestCase):
    def test_target_rejects_non_date_column_and_lists_candidates(self) -> None:
        """Picking an ID column as the date should be rejected with the real date columns listed."""
        table = Table(name="tickets", columns=["접수일시", "티켓번호"], rows=[{"접수일시": "2026.07.06 09:30", "티켓번호": 1}])
        issues = validate_target({"table": "tickets", "date_column": "티켓번호"}, {"tickets": table}, allow_measure=False)
        self.assertTrue(any("날짜로 읽히지 않습니다" in issue for issue in issues))
        self.assertTrue(any("접수일시" in issue for issue in issues))
        self.assertEqual(validate_target({"table": "tickets", "date_column": "접수일시"}, {"tickets": table}, allow_measure=False), [])

    def test_target_sum_mode_rejects_identifier_measure(self) -> None:
        """In sum mode a unique integer column should be refused as an identifier."""
        table = Table(
            name="tickets",
            columns=["접수일시", "티켓번호", "처리시간_분"],
            rows=[{"접수일시": "2026.07.06 09:30", "티켓번호": number, "처리시간_분": 12.5} for number in range(5)],
        )
        tables = {"tickets": table}
        bad = validate_target({"table": "tickets", "date_column": "접수일시", "measure": "티켓번호"}, tables, allow_measure=True)
        self.assertTrue(any("식별자" in issue for issue in bad))
        good = validate_target({"table": "tickets", "date_column": "접수일시", "measure": "처리시간_분"}, tables, allow_measure=True)
        self.assertEqual(good, [])

    def test_explanation_rejects_invented_numbers_and_foreign_script(self) -> None:
        """Numbers not given by code and Chinese characters should be fed back as issues."""
        allowed = [6.1, 14.0, 412.3]
        self.assertEqual(validate_explanation({"lines": ["오차 6.1%로 골랐습니다.", "하루 평균 412명입니다.", "14일 예측입니다."]}, allowed), [])
        issues = validate_explanation({"lines": ["오차 3.2%로 골랐습니다.", "预测 결과입니다.", "괜찮습니다."]}, allowed)
        self.assertTrue(any("3.2" in issue for issue in issues))
        self.assertTrue(any("한자" in issue for issue in issues))


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.dataset_dir = make_dataset(self.root)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def run_with(self, replies: list[Any], name: str) -> tuple[dict[str, Any], FakeLLM, RunLog]:
        """Run the pipeline with scripted replies into its own run folder."""
        llm = FakeLLM(replies)
        log = RunLog("forecast", "toy_tickets", "fake", out_dir=self.root / name)
        return run_forecast(self.dataset_dir, llm=llm, log=log), llm, log  # type: ignore[arg-type]

    def test_happy_path_writes_all_outputs(self) -> None:
        """Valid replies should give a chosen method, a 14-row CSV, HTML with a score slot, and result.json."""
        result, llm, log = self.run_with([GOOD_TARGET, GOOD_METHODS, DIRECT_REPLY, DIRECT_REPLY, GOOD_EXPLANATION], "happy")
        self.assertEqual(llm.replies, [])
        self.assertEqual(result["target"]["table"], "tickets")
        self.assertIn(result["chosen"]["method"], ("seasonal_naive", "holt_winters"))
        self.assertFalse(result["chosen"]["llm_favourite_won"], "moving_average was the LLM's first pick but should lose")
        self.assertIsNotNone(result["backtest"]["llm_direct"]["mape"])
        with (log.dir / "forecast.csv").open(encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 14)
        self.assertEqual(rows[0]["date"], (START_DAY + timedelta(days=INPUT_DAYS)).isoformat())
        self.assertEqual(rows[0]["llm_direct_forecast"], "20")
        self.assertIn(HOLDOUT_START, (log.dir / "forecast.html").read_text(encoding="utf-8"))
        self.assertTrue((log.dir / "result.json").exists())
        self.assertNotIn("answer", " ".join(llm.prompts))

    def test_invalid_replies_are_fed_back_then_fall_back(self) -> None:
        """Wrong columns, bad settings and invented numbers should be retried and then replaced by code defaults."""
        bad_target = {"table": "tickets", "date_column": "티켓번호"}
        bad_methods = {**GOOD_METHODS, "candidates": [{"method": "moving_average", "params": {}}, {"method": "holt_winters", "params": {"alpha": 2}}]}
        invented = {"lines": ["오차 1.234%입니다.", "평균 999명입니다.", "좋습니다."]}
        replies = [bad_target] * 3 + [bad_methods] * 3 + [DIRECT_REPLY, DIRECT_REPLY] + [invented] * 2
        result, llm, _ = self.run_with(replies, "fallback")
        self.assertEqual(llm.replies, [])
        self.assertTrue(result["target"]["fallback"])
        self.assertEqual(result["target"]["date_column"], "접수일시")
        self.assertTrue(result["llm_judgement"]["fallback"])
        self.assertEqual(len(result["backtest"]["candidates"]), 2)
        self.assertTrue(result["explanation"]["fallback"])
        self.assertIn("다음 문제를 고쳐", llm.prompts[1])

    def test_score_compares_method_direct_and_baseline(self) -> None:
        """score_run should read the hidden answer and fill the HTML slot with three errors."""
        _, _, log = self.run_with([GOOD_TARGET, GOOD_METHODS, DIRECT_REPLY, DIRECT_REPLY, GOOD_EXPLANATION], "scored")
        score = score_run(log.dir, self.dataset_dir)
        self.assertTrue(score["scored"])
        self.assertEqual(score["days_scored"], 14)
        self.assertEqual(score["seasonal_naive"]["mape"], 0.0, "the toy series repeats exactly every week")
        self.assertLess(score["method"]["mape"], 1.0)
        self.assertGreater(score["llm_direct"]["mape"], 0.0)
        write_score(log.dir, score)
        page = (log.dir / "forecast.html").read_text(encoding="utf-8")
        self.assertIn("LLM 직접 예측", page)
        self.assertNotIn("아직 하지 않았습니다", page)
        self.assertTrue((log.dir / "score.json").exists())

    def test_score_skips_sum_target(self) -> None:
        """A run that forecast a measure sum should not be scored against row counts."""
        _, _, log = self.run_with([GOOD_TARGET, GOOD_METHODS, DIRECT_REPLY, DIRECT_REPLY, GOOD_EXPLANATION], "sum")
        result_path = log.dir / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        result["target"]["measure"] = "처리시간_분"
        result_path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        score = score_run(log.dir, self.dataset_dir)
        self.assertFalse(score["scored"])


if __name__ == "__main__":
    unittest.main()
