"""분석 리포트 앱 단위 시험. LLM 없이 가짜 답으로 코드 부분만 본다. 실행: `python -m unittest discover -s tests -t .`"""

from __future__ import annotations

import csv
import json
import random
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from llm_lab.apps.analyst.actions import action_issues, build_action_schema, is_duplicate_issue, query_key
from llm_lab.apps.analyst.findings import findings_issues, verify_finding
from llm_lab.apps.analyst.hints import find_date_spans, series_deviations
from llm_lab.apps.analyst.runner import run_analysis
from llm_lab.apps.analyst.score import score_run
from llm_lab.core.agent import RunLog
from llm_lab.core.aggregate import run_query
from llm_lab.core.llm import LLMReply, LLMTimings
from llm_lab.core.table import Table, load_input_folder

FIRST_DAY = date(2026, 1, 5)
DAYS = 56
SPIKE_DAY = "2026-02-04"
MISSING_DAY = "2026-02-11"
SLOW_FROM, SLOW_TO = "2026-02-16", "2026-02-22"


def write_sample_dataset(folder: Path) -> Path:
    """Write a small synthetic sales dataset with a spike, a missing day and a slow week."""
    randomizer = random.Random(3)
    input_dir = folder / "sample_sales" / "input"
    input_dir.mkdir(parents=True)
    with (input_dir / "sales.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["order_date", "order_id", "store", "amount"])
        order_number = 1
        for offset in range(DAYS):
            day = (FIRST_DAY + timedelta(days=offset)).isoformat()
            for store in ("강남", "잠실"):
                rows = 20 + randomizer.randint(-2, 2)
                if store == "강남" and day == SPIKE_DAY:
                    rows = 60
                if store == "잠실" and day == MISSING_DAY:
                    rows = 0
                for _ in range(rows):
                    amount = 100 + randomizer.randint(-10, 10)
                    if store == "잠실" and SLOW_FROM <= day <= SLOW_TO:
                        amount *= 2
                    writer.writerow([day, f"S{order_number}", store, amount])
                    order_number += 1
    return folder / "sample_sales"


def daily_count_query(**overrides: Any) -> dict[str, Any]:
    """Return a store-by-day count query with optional overrides."""
    query = {
        "table": "sales", "measure": None, "agg": "count", "group_by": ["store"],
        "time": {"column": "order_date", "grain": "day"}, "filters": {}, "sort": "time", "limit": None,
    }
    query.update(overrides)
    return query


def finding(**overrides: Any) -> dict[str, Any]:
    """Return a correct finding about the spike day, with optional overrides."""
    payload = {
        "start_date": SPIKE_DAY, "end_date": SPIKE_DAY, "table": "sales", "column": "store", "value": "강남",
        "metric": "count", "direction": "up", "ratio": 3.0, "evidence_query_index": 1,
    }
    payload.update(overrides)
    return payload


class SampleDataTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        cls.dataset_dir = write_sample_dataset(Path(cls.temp.name))
        cls.tables: dict[str, Table] = load_input_folder(cls.dataset_dir)
        cls.spans = find_date_spans(cls.tables)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()


class ActionValidationTests(SampleDataTestCase):
    def check(self, action: dict[str, Any], *, executed_keys: dict[str, int] | None = None, queries_run: int = 0) -> list[str]:
        """Return issues for an action against the sample tables."""
        return action_issues(action, self.tables, spans=self.spans, executed_keys=executed_keys or {}, queries_run=queries_run)

    def test_valid_query_passes(self) -> None:
        """A well-formed query on existing columns should have no issues."""
        self.assertEqual(self.check({"action": "query", "purpose": "매장별 일별 건수", "query": daily_count_query()}), [])

    def test_unknown_column_is_reported(self) -> None:
        """A made-up column should be reported by the core validator."""
        issues = self.check({"action": "query", "purpose": "x", "query": daily_count_query(group_by=["지점"])})
        self.assertTrue(any("지점" in issue for issue in issues))

    def test_missing_filter_value_lists_real_values(self) -> None:
        """A filter value that never occurs should be rejected with the real values listed."""
        issues = self.check({"action": "query", "purpose": "x", "query": daily_count_query(filters={"store": "강남점"})})
        self.assertEqual(len(issues), 1)
        self.assertIn("강남, 잠실", issues[0])

    def test_date_column_filter_points_to_date_range(self) -> None:
        """Filtering on the date column should be redirected to date_from/date_to."""
        issues = self.check({"action": "query", "purpose": "x", "query": daily_count_query(filters={"order_date": SPIKE_DAY})})
        self.assertEqual(len(issues), 1)
        self.assertIn("date_from", issues[0])

    def test_date_outside_data_is_rejected(self) -> None:
        """date_from outside the data period should be rejected."""
        issues = self.check({"action": "query", "purpose": "x", "query": daily_count_query(date_from="2025-01-01")})
        self.assertTrue(any("데이터 기간" in issue for issue in issues))

    def test_finish_needs_two_queries(self) -> None:
        """Finishing before two queries ran should be refused, and allowed after."""
        action = {"action": "finish", "purpose": "끝", "query": None}
        self.assertTrue(self.check(action, queries_run=1))
        self.assertEqual(self.check(action, queries_run=2), [])

    def test_schema_fixes_table_and_column_names(self) -> None:
        """The level-1 schema should only allow real table, column and date column names."""
        schema = build_action_schema(self.tables, self.spans)
        query_schema = schema["properties"]["query"]["anyOf"][0]["properties"]
        self.assertEqual(query_schema["table"]["enum"], ["sales"])
        self.assertEqual(query_schema["group_by"]["items"]["enum"], ["store", "amount"])
        self.assertEqual(query_schema["measure"]["anyOf"][0]["enum"], ["amount"])
        self.assertEqual(query_schema["time"]["anyOf"][0]["properties"]["column"]["enum"], ["order_date"])
        self.assertFalse(query_schema["filters"]["additionalProperties"])

    def test_repeated_query_is_a_loop(self) -> None:
        """The same query with another sort, limit or group order should be flagged as a repeat."""
        first = daily_count_query(group_by=["store", "order_id"])
        again = daily_count_query(group_by=["order_id", "store"], sort="desc", limit=5)
        issues = self.check({"action": "query", "purpose": "다시", "query": again}, executed_keys={query_key(first): 2})
        self.assertTrue(is_duplicate_issue(issues))
        self.assertIn("Q2", issues[0])

    def test_loop_message_suggests_unexplored_columns(self) -> None:
        """A repeat should be answered with the columns not split yet, so a small model can move on."""
        query = daily_count_query(group_by=[])
        action = {"action": "query", "purpose": "다시", "query": query}
        issues = action_issues(action, self.tables, spans=self.spans, executed_keys={query_key(query): 1}, queries_run=1, unexplored_columns=["store"])
        self.assertIn("아직 쪼개 보지 않은 열: store", issues[0])


class HintTests(SampleDataTestCase):
    def test_spike_and_missing_day_are_found(self) -> None:
        """Code hints should surface the spike day and the day with no rows (filled as zero)."""
        query = daily_count_query()
        result = run_query(query, self.tables)
        deviations = series_deviations(query, result.rows, span=self.spans[("sales", "order_date")], top=5)
        found = {(deviation.label(), deviation.start, deviation.direction) for deviation in deviations}
        self.assertIn(("store=강남", SPIKE_DAY, "up"), found)
        self.assertIn(("store=잠실", MISSING_DAY, "down"), found)

    def test_flat_series_gives_no_hint(self) -> None:
        """A series without events should produce no hints."""
        query = daily_count_query(group_by=[], filters={"store": "강남"}, date_to="2026-01-31")
        result = run_query(query, self.tables)
        self.assertEqual(series_deviations(query, result.rows, span=self.spans[("sales", "order_date")]), [])

    def test_tiny_count_series_gives_no_hint(self) -> None:
        """A jump from about one row a day to ten should not be hinted as an event (noise in tiny groups)."""
        query = daily_count_query(group_by=[])
        rows = [{"period": (FIRST_DAY + timedelta(days=offset)).isoformat(), "value": 10 if offset == 30 else 1} for offset in range(DAYS)]
        self.assertEqual(series_deviations(query, rows, span=self.spans[("sales", "order_date")]), [])

    def test_weekly_mean_finds_slow_week(self) -> None:
        """A weekly mean by store should flag the week where one store's amount doubled."""
        query = daily_count_query(agg="mean", measure="amount", time={"column": "order_date", "grain": "week"})
        result = run_query(query, self.tables)
        deviations = series_deviations(query, result.rows, span=self.spans[("sales", "order_date")])
        self.assertEqual((deviations[0].label(), deviations[0].start, deviations[0].end), ("store=잠실", SLOW_FROM, SLOW_TO))


class VerificationTests(SampleDataTestCase):
    executed = {1: daily_count_query(), 2: daily_count_query(group_by=[])}

    def verify(self, payload: dict[str, Any]) -> Any:
        """Return the code check of one finding."""
        return verify_finding(1, payload, self.tables, spans=self.spans, executed=self.executed)

    def test_correct_claim_is_verified(self) -> None:
        """A claim whose numbers match the data should be verified."""
        check = self.verify(finding())
        self.assertTrue(check.verified, check.reason)
        self.assertAlmostEqual(check.actual_ratio, 3.0, delta=0.3)

    def test_wrong_ratio_is_not_verified(self) -> None:
        """A ratio far from the measured one should be marked as a number mismatch."""
        check = self.verify(finding(ratio=1.5))
        self.assertFalse(check.verified)
        self.assertEqual(check.status, "숫자 불일치")

    def test_wrong_direction_is_not_verified(self) -> None:
        """Claiming a drop where the data rose should be marked as wrong direction."""
        check = self.verify(finding(direction="down", ratio=0.3))
        self.assertEqual(check.status, "방향 틀림")

    def test_unrelated_evidence_is_not_verified(self) -> None:
        """A true claim citing a query that never split by store should fail the evidence check."""
        check = self.verify(finding(evidence_query_index=2))
        self.assertEqual(check.status, "근거 불일치")

    def test_missing_day_and_mean_claims(self) -> None:
        """A vanished day and a doubled mean should both verify."""
        missing = self.verify(finding(start_date=MISSING_DAY, end_date=MISSING_DAY, value="잠실", direction="down", ratio=0.0))
        self.assertTrue(missing.verified, missing.reason)
        doubled = self.verify(finding(start_date=SLOW_FROM, end_date=SLOW_TO, value="잠실", metric="amount", ratio=2.0))
        self.assertTrue(doubled.verified, doubled.reason)

    def test_format_issues_are_listed(self) -> None:
        """Bad dates, unknown values and a missing evidence index should all be reported."""
        payload = {"findings": [finding(start_date="2026-02-30", value="부산", evidence_query_index=9)], "report": "요약"}
        issues = findings_issues(payload, self.tables, executed=self.executed)
        self.assertEqual(len(issues), 3)

    def test_date_column_and_duplicate_findings_are_rejected(self) -> None:
        """A finding split by the date column and a copy-pasted duplicate should both be sent back."""
        dated = finding(column="order_date", value=SPIKE_DAY)
        issues = findings_issues({"findings": [dated, finding(), finding()], "report": "요약"}, self.tables, executed=self.executed)
        self.assertEqual(len(issues), 2)
        self.assertIn("날짜 열", issues[0])
        self.assertIn("발견 2과 같은", issues[1])

    def test_foreign_script_in_report_is_rejected(self) -> None:
        """A report mixing Chinese characters should be sent back."""
        issues = findings_issues({"findings": [], "report": "결제 문의가 增加했습니다"}, self.tables, executed=self.executed)
        self.assertTrue(any("한자" in issue for issue in issues))


class FakeLLM:
    """Return scripted JSON replies in order, like llama-server would."""

    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.calls = 0

    def chat(self, messages: list[dict[str, str]], *, schema: Any = None, max_tokens: int = 512, temperature: float = 0.2, seed: int = 7) -> LLMReply:
        """Return the next scripted reply."""
        payload = self.replies[self.calls]
        self.calls += 1
        return LLMReply(text=json.dumps(payload, ensure_ascii=False), data=payload, timings=LLMTimings(wall_seconds=0.1))


class LoopTests(SampleDataTestCase):
    def run_fake(self, replies: list[Any], *, max_steps: int = 6) -> tuple[dict[str, Any], Path]:
        """Run the full loop with scripted replies into a temporary run folder."""
        run_dir = Path(self.temp.name) / f"run_{self.id().rsplit('.', 1)[-1]}"
        log = RunLog("analyst", "sample_sales", "fake", out_dir=run_dir)
        result = run_analysis(self.dataset_dir, llm=FakeLLM(replies), log=log, max_steps=max_steps)
        return result, run_dir

    def test_full_run_writes_report_and_verifies(self) -> None:
        """Query, query, finish, findings should produce verified findings and all output files."""
        replies = [
            {"action": "query", "purpose": "매장별 일별 건수", "query": daily_count_query()},
            {"action": "query", "purpose": "매장별 주별 평균 금액", "query": daily_count_query(agg="mean", measure="amount", time={"column": "order_date", "grain": "week"})},
            {"action": "finish", "purpose": "충분함", "query": None},
            {"findings": [finding(), finding(start_date=SLOW_FROM, end_date=SLOW_TO, value="잠실", metric="amount", ratio=2.0, evidence_query_index=2)],
             "report": "강남 매장 주문이 하루 3배로 늘었고, 잠실 매장 금액이 일주일간 2배였습니다."},
        ]
        result, run_dir = self.run_fake(replies)
        self.assertEqual(result["queries_run"], 2)
        self.assertEqual(result["verified_count"], 2)
        for name in ("report.md", "report.html", "result.json", "log.jsonl", "chart_1.svg"):
            self.assertTrue((run_dir / name).exists(), name)
        self.assertIn("확인됨", (run_dir / "report.md").read_text(encoding="utf-8"))

    def test_repeating_the_same_query_stops_the_loop(self) -> None:
        """A model that keeps repeating one query should be logged as looping and stopped."""
        query = daily_count_query()
        replies = [{"action": "query", "purpose": "같은 것", "query": query}] * 7 + [{"findings": [], "report": "특이한 일을 찾지 못했습니다."}]
        result, run_dir = self.run_fake(replies)
        self.assertEqual([step["status"] for step in result["steps"]], ["ran", "loop", "loop"])
        self.assertEqual(result["loop_attempts"], 6)
        self.assertIn("반복", result["stop_reason"])
        self.assertIn("loop_detected", (run_dir / "log.jsonl").read_text(encoding="utf-8"))


class ScoreTests(unittest.TestCase):
    def test_found_partial_false_and_unverified_are_counted(self) -> None:
        """Scoring should count a found event, a partial match, a false finding and an unverified one."""
        events = [
            {"id": "E1", "title": "강남 하루 3배", "kind": "volume", "table": "sales", "start": SPIKE_DAY, "end": SPIKE_DAY,
             "filter": {"store": "강남"}, "column": None, "expected_ratio": 3.0},
            {"id": "E2", "title": "잠실 하루 누락", "kind": "drop", "table": "sales", "start": MISSING_DAY, "end": MISSING_DAY,
             "filter": {"store": "잠실"}, "column": None, "expected_ratio": 0.0},
            {"id": "E3", "title": "전체 금액 1.5배", "kind": "metric", "table": "sales", "start": SLOW_FROM, "end": SLOW_TO,
             "filter": {}, "column": "amount", "expected_ratio": 1.5},
        ]
        verified = {"verified": True}
        findings = [
            {**finding(), "check": verified},
            {**finding(start_date=MISSING_DAY, end_date=MISSING_DAY, column="", value="", direction="down", ratio=0.5), "check": verified},
            {**finding(start_date=SLOW_FROM, end_date=SLOW_TO, column="", value="", metric="amount", ratio=1.5), "check": {"verified": False}},
            {**finding(start_date="2026-01-12", end_date="2026-01-12"), "check": verified},
        ]
        with tempfile.TemporaryDirectory() as temp:
            run_dir, dataset_dir = Path(temp) / "run", Path(temp) / "data"
            (dataset_dir / "answer").mkdir(parents=True)
            run_dir.mkdir()
            (run_dir / "result.json").write_text(json.dumps({"findings": findings}, ensure_ascii=False), encoding="utf-8")
            (dataset_dir / "answer" / "answer_key.json").write_text(json.dumps({"name": "sample", "events": events}, ensure_ascii=False), encoding="utf-8")
            score = score_run(run_dir, dataset_dir)
        self.assertEqual(score["events_found"], 1)
        self.assertEqual([row["found"] for row in score["events"]], [True, False, False])
        self.assertEqual((score["partial"], score["false_findings"], score["unverified"]), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
