"""데이터 공장의 LLM 부분(설계도 초안 조립·검사, 행 직접 쓰기 검사) 단위 시험. LLM 서버 없이 가짜 답으로 돈다."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from typing import Any

from llm_lab.core.agent import RunLog
from llm_lab.core.llm import LLMReply, LLMTimings
from llm_lab.datagen import llm_writer, row_demo
from llm_lab.datagen.blueprint import normalize_blueprint

BLUEPRINT_DIR = Path(__file__).resolve().parents[1] / "blueprints"

GOOD_SCENARIO: dict[str, Any] = {
    "name": "warehouse_outbound",
    "title": "물류센터 일별 출고",
    "table_name": "shipments",
    "id_column": "출고번호",
    "date_column": "출고일시",
    "daily_rows": 200,
    "weekly_pattern": "평일에 많음",
    "category_columns": ["센터", "상품군"],
    "number_columns": ["수량"],
    "text_columns": ["메모"],
}
GOOD_DETAILS: dict[str, dict[str, Any]] = {
    "센터": {"values": [{"value": "A센터", "weight": 50}, {"value": "B센터", "weight": 30}, {"value": "C센터", "weight": 20}]},
    "상품군": {"values": [{"value": "식품", "weight": 60}, {"value": "생활용품", "weight": 40}]},
    "수량": {"mean": 12, "sd": 4, "min": 1, "max": 60, "decimals": 0},
    "메모": {"samples": ["파손 주의", "빠른 출고 요청", "부분 출고"]},
}
GOOD_EVENTS: list[dict[str, Any]] = [
    {"title": "B센터 3일간 출고 3배", "kind": "volume", "filter": "센터=B센터",
     "metric_column": "", "factor": 3.0, "start_day": 30, "days": 3},
    {"title": "식품 2주간 수량 1.6배", "kind": "metric", "filter": "상품군=식품",
     "metric_column": "수량", "factor": 1.6, "start_day": 60, "days": 14},
]


def make_reply(data: Any) -> LLMReply:
    """Return an LLMReply that looks like a schema-constrained llama-server answer."""
    return LLMReply(
        text=json.dumps(data, ensure_ascii=False),
        data=data,
        timings=LLMTimings(prompt_tokens=100, predicted_tokens=20, wall_seconds=0.1),
        finish_reason="stop",
    )


class ScriptedLLM:
    """Fake LocalLLM that answers each step kind from its own queue of prepared replies."""

    def __init__(self, *, scenarios: list[Any], details: dict[str, list[Any]], events: list[Any]) -> None:
        self.scenarios = list(scenarios)
        self.details = {name: list(replies) for name, replies in details.items()}
        self.events = list(events)
        self.calls = 0

    def chat(self, messages: list[dict[str, str]], **options: Any) -> LLMReply:
        """Return the next prepared reply for the step identified by the schema."""
        self.calls += 1
        properties = options["schema"]["properties"]
        if "category_columns" in properties:
            return make_reply(self._next(self.scenarios))
        if "events" in properties:
            return make_reply({"events": self._next(self.events)})
        column_name = messages[1]["content"].split("2단계: 열 '", 1)[1].split("'", 1)[0]
        return make_reply(self._next(self.details[column_name]))

    @staticmethod
    def _next(queue: list[Any]) -> Any:
        return queue.pop(0) if len(queue) > 1 else queue[0]


def make_log(temp_dir: str) -> RunLog:
    """Return a RunLog that writes into a temporary folder."""
    return RunLog("test", "draft", "fake", out_dir=Path(temp_dir))


class BlueprintAssemblyTests(unittest.TestCase):
    def test_assembled_blueprint_passes_validation_with_code_defaults(self) -> None:
        """Step answers plus code defaults should form a valid blueprint with id, dates and forecast filled in."""
        blueprint = llm_writer.assemble_blueprint("물류센터 일별 출고 데이터", GOOD_SCENARIO, GOOD_DETAILS, GOOD_EVENTS)
        normalized = normalize_blueprint(blueprint)
        table = normalized["tables"][0]
        self.assertEqual(table["columns"][0], {"name": "출고번호", "kind": "id", "prefix": "SHI-", "start": 100001, "null_percent": 0})
        self.assertEqual(table["daily"]["weekday_factors"], llm_writer.WEEKLY_PATTERNS["평일에 많음"])
        self.assertEqual(normalized["forecast"], {"table": "shipments", "holdout_days": llm_writer.DRAFT_HOLDOUT_DAYS})
        self.assertEqual(normalized["events"][0]["start"], "2026-02-04")
        self.assertEqual(normalized["events"][1]["column"], "수량")
        self.assertEqual(table["columns"][1]["values"], {"A센터": 50, "B센터": 30, "C센터": 20})

    def test_same_topic_gives_same_seed(self) -> None:
        """The seed should come from the topic so a draft can be regenerated without the LLM."""
        first = llm_writer.assemble_blueprint("주제", GOOD_SCENARIO, GOOD_DETAILS, [])
        second = llm_writer.assemble_blueprint("주제", GOOD_SCENARIO, GOOD_DETAILS, [])
        self.assertEqual(first["seed"], second["seed"])

    def test_event_filter_options_come_from_real_values(self) -> None:
        """The filter enum should list "전체" and every real column=value pair, and map back to a filter dict."""
        options = llm_writer.filter_options(GOOD_SCENARIO, GOOD_DETAILS)
        self.assertEqual(options[:3], ["전체", "센터=A센터", "센터=B센터"])
        whole_event = dict(GOOD_EVENTS[0], filter="전체")
        blueprint = llm_writer.assemble_blueprint("주제", GOOD_SCENARIO, GOOD_DETAILS, [whole_event])
        self.assertEqual(blueprint["events"][0]["filter"], {})

    def test_drop_event_uses_full_drop(self) -> None:
        """A drop event should become percent 100 without a factor."""
        drop_event = dict(GOOD_EVENTS[0], kind="drop", factor=1)
        blueprint = llm_writer.assemble_blueprint("주제", GOOD_SCENARIO, GOOD_DETAILS, [drop_event])
        self.assertEqual(blueprint["events"][0]["percent"], 100)
        self.assertNotIn("factor", blueprint["events"][0])


class StepValidatorTests(unittest.TestCase):
    def test_good_scenario_has_no_issues(self) -> None:
        """A complete step-1 answer should pass."""
        self.assertEqual(llm_writer.scenario_issues(GOOD_SCENARIO), [])

    def test_scenario_without_number_and_with_duplicate_name_is_reported(self) -> None:
        """Missing number columns and duplicated names should both be listed."""
        scenario = copy.deepcopy(GOOD_SCENARIO)
        scenario["number_columns"] = []
        scenario["text_columns"] = ["센터"]
        issues = llm_writer.scenario_issues(scenario)
        self.assertTrue(any("number_columns" in issue for issue in issues), issues)
        self.assertTrue(any("'센터'" in issue for issue in issues), issues)

    def test_repeated_id_and_date_columns_are_removed_by_code(self) -> None:
        """Columns repeating id_column or date_column should be dropped by code and reported as code fixes."""
        scenario = copy.deepcopy(GOOD_SCENARIO)
        scenario["category_columns"] = ["출고번호", "센터", "상품군"]
        scenario["text_columns"] = ["출고일시", "메모"]
        fixes = llm_writer.repair_scenario(scenario)
        self.assertEqual(len(fixes), 2)
        self.assertEqual(llm_writer.scenario_columns(scenario), llm_writer.scenario_columns(GOOD_SCENARIO))
        self.assertEqual(llm_writer.scenario_issues(scenario), [])

    def test_number_detail_mistakes_are_reported(self) -> None:
        """A mean outside min~max and a zero sd should be reported in Korean."""
        issues = llm_writer.column_detail_issues("수량", "number", {"mean": 80, "sd": 0, "min": 1, "max": 60, "decimals": 0})
        self.assertTrue(any("mean(80)" in issue for issue in issues), issues)
        self.assertTrue(any("sd" in issue for issue in issues), issues)

    def test_category_duplicates_are_merged_by_code(self) -> None:
        """Repeated category values should be merged by code, and a single remaining value should still be reported."""
        detail = {"values": [{"value": "A센터", "weight": 5}, {"value": "A센터", "weight": 5}]}
        fixes = llm_writer.repair_column_detail("센터", "category", detail)
        self.assertEqual(len(fixes), 1)
        self.assertEqual(detail["values"], [{"value": "A센터", "weight": 10}])
        issues = llm_writer.column_detail_issues("센터", "category", detail)
        self.assertTrue(any("2개 이상" in issue for issue in issues), issues)

    def test_repeated_text_samples_are_dropped_by_code(self) -> None:
        """Repeated text samples should be removed by code and reported as a fix."""
        detail = {"samples": ["출고 완료", "재고 부족", "재고 부족"]}
        fixes = llm_writer.repair_column_detail("메모", "text", detail)
        self.assertEqual(detail["samples"], ["출고 완료", "재고 부족"])
        self.assertIn("1개", fixes[0])

    def test_good_details_pass(self) -> None:
        """Every good column detail should pass its step check."""
        for column in llm_writer.scenario_columns(GOOD_SCENARIO):
            with self.subTest(column=column["name"]):
                self.assertEqual(llm_writer.column_detail_issues(column["name"], column["kind"], GOOD_DETAILS[column["name"]]), [])

    def test_event_mistakes_are_reported_in_llm_terms(self) -> None:
        """Unknown filter values, late start days and factors near 1 should be explained with start_day wording."""
        events = [
            dict(GOOD_EVENTS[0], filter="센터=D센터"),
            dict(GOOD_EVENTS[1], factor=1.1, start_day=100, days=10),
        ]
        issues = llm_writer.event_issues(events, GOOD_SCENARIO, GOOD_DETAILS, check_dataset=False)
        self.assertTrue(any("'센터=D센터'" in issue and "센터=A센터" in issue for issue in issues), issues)
        self.assertTrue(any("1에 너무 가깝" in issue for issue in issues), issues)
        self.assertTrue(any("start_day 100" in issue for issue in issues), issues)

    def test_good_events_are_detectable_in_generated_data(self) -> None:
        """Good events should pass validation including the generate-and-measure check."""
        self.assertEqual(llm_writer.event_issues(GOOD_EVENTS, GOOD_SCENARIO, GOOD_DETAILS, topic="주제"), [])


class DraftLoopTests(unittest.TestCase):
    def test_feedback_fixes_a_wrong_event_and_draft_passes(self) -> None:
        """A wrong first event answer should be fed back and the second answer accepted."""
        bad_events = [dict(GOOD_EVENTS[0], factor=1.1), GOOD_EVENTS[1]]
        fake = ScriptedLLM(
            scenarios=[GOOD_SCENARIO],
            details={name: [detail] for name, detail in GOOD_DETAILS.items()},
            events=[bad_events, GOOD_EVENTS],
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            result = llm_writer.write_blueprint_draft(fake, "물류센터 일별 출고 데이터", log=make_log(temp_dir))
            saved = llm_writer.save_draft(result, Path(temp_dir) / "drafts")
            self.assertEqual(saved.name, "warehouse_outbound.json")
        self.assertTrue(result.success, result.remaining_issues)
        self.assertEqual(result.step_attempts[llm_writer.STEP_EVENTS], 2)
        self.assertEqual(result.total_attempts, 1 + 4 + 2)
        self.assertEqual(len(result.event_checks), 2)

    def test_failure_after_limit_keeps_last_draft_and_issues(self) -> None:
        """When the LLM never fixes an issue the draft should be kept, marked failed and the issue reported."""
        broken_quantity = {"mean": 80, "sd": 4, "min": 1, "max": 60, "decimals": 0}
        details = {name: [detail] for name, detail in GOOD_DETAILS.items()}
        details["수량"] = [broken_quantity]
        fake = ScriptedLLM(scenarios=[GOOD_SCENARIO], details=details, events=[GOOD_EVENTS])
        with tempfile.TemporaryDirectory() as temp_dir:
            result = llm_writer.write_blueprint_draft(fake, "주제", log=make_log(temp_dir), max_attempts=2)
            saved = llm_writer.save_draft(result, Path(temp_dir) / "drafts")
            self.assertEqual(saved.name, "warehouse_outbound.failed.json")
            self.assertEqual(json.loads(saved.read_text(encoding="utf-8"))["name"], "warehouse_outbound")
        self.assertFalse(result.success)
        self.assertIn("2_column:수량", result.failed_steps)
        self.assertEqual(result.step_attempts["2_column:수량"], 2)

    def test_scenario_failure_stops_early(self) -> None:
        """If step 1 never passes, later steps should not run and the issues should be returned."""
        scenario = dict(GOOD_SCENARIO, category_columns=["출고번호"])
        fake = ScriptedLLM(scenarios=[scenario], details={}, events=[GOOD_EVENTS])
        with tempfile.TemporaryDirectory() as temp_dir:
            result = llm_writer.write_blueprint_draft(fake, "주제", log=make_log(temp_dir), max_attempts=2)
        self.assertFalse(result.success)
        self.assertEqual(fake.calls, 2)
        self.assertEqual(result.failed_steps, [llm_writer.STEP_SCENARIO])
        self.assertTrue(result.remaining_issues[0].startswith("[1단계]"))


class RowDemoCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        payload = json.loads((BLUEPRINT_DIR / "cs_tickets.json").read_text(encoding="utf-8"))
        self.blueprint = normalize_blueprint(payload)
        self.rules = row_demo.build_column_rules(self.blueprint, "tickets")

    def test_rules_follow_the_preset(self) -> None:
        """Rules should start with the date column and know the agent ID range."""
        self.assertEqual([rule.name for rule in self.rules][:2], ["접수일시", "티켓번호"])
        agent_rule = next(rule for rule in self.rules if rule.name == "상담원ID")
        self.assertEqual((agent_rule.allowed_values[0], agent_rule.allowed_values[-1]), ("1001", "1040"))

    def test_clean_rows_have_no_problems(self) -> None:
        """Well-formed rows with a header should all count as valid."""
        text = (
            "접수일시,티켓번호,채널,문의유형,상담원ID,처리시간_분,만족도,제목\n"
            "2026.07.06 09:05,CS-260001,전화,배송,1003,7.5,4,배송이 아직 안 왔어요\n"
            "2026.07.06 09:30,CS-260002,채팅,결제,1012,12.0,,결제가 두 번 됐어요\n"
        )
        report = row_demo.check_rows(text, self.rules, requested_rows=2, demo_start=date(2026, 7, 6))
        self.assertTrue(report.header_seen)
        self.assertEqual((report.data_lines, report.valid_rows), (2, 2))
        self.assertEqual(report.problem_counts, {})

    def test_broken_rows_are_classified(self) -> None:
        """Typical LLM mistakes should each land in their own problem bucket."""
        text = (
            "```csv\n"
            "2026.07.06 10:00,CS-260001,전화,배송,1003,7.5,4,배송 문의\n"
            "2026.07.06 09:00,CS-260001,팩스,배송,1099,300,4,배송 문의\n"
            "2026.07.20 09:00,CS-260003,전화,배송,1003,7.5,4,배송, 그리고 반품\n"
            "2026-07-07 09:00,,전화,배송,1003,7.555,6,배송 문의\n"
            "```\n"
        )
        report = row_demo.check_rows(text, self.rules, requested_rows=50, demo_start=date(2026, 7, 6))
        self.assertEqual(report.extra_text_lines, 2)
        self.assertEqual(report.data_lines, 4)
        self.assertEqual(report.valid_rows, 1)
        for problem_key in ("date_order", "id_duplicate", "category_value", "ref_value", "number_range",
                            "column_count", "date_format", "blank_not_allowed", "number_decimals"):
            with self.subTest(problem=problem_key):
                self.assertIn(problem_key, report.problem_counts)

    def test_extrapolation_scales_measured_speed(self) -> None:
        """Ten thousand rows should be estimated from the measured seconds and tokens per row."""
        report = row_demo.RowCheckReport(requested_rows=50, data_lines=50, valid_rows=40)
        result = row_demo.RowDemoResult(
            blueprint_name="cs_tickets", table_name="tickets", report=report, raw_text="",
            llm_seconds=100.0, predicted_tokens=2000, prompt_tokens=500, finish_reason="stop",
            factory_seconds=1.0, factory_rows=40_000,
        )
        estimate = row_demo.extrapolate(result)
        self.assertEqual(estimate["llm_seconds"], 20_000)
        self.assertEqual(estimate["llm_tokens"], 400_000)
        self.assertEqual(estimate["llm_valid_rows"], 8_000)
        self.assertEqual(estimate["llm_calls_needed"], 53)
        self.assertEqual(estimate["factory_seconds"], 0.25)


if __name__ == "__main__":
    unittest.main()
