"""대시보드 빌더 단위 시험. 가짜 LLM 답으로 코드 부분(설계 검사, 역할 오용, 그리기, 채점)을 확인한다. 표준 라이브러리 unittest만 쓴다."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from llm_lab.apps.dashboard.anomalies import DailySeries, build_daily_series, flag_unusual_days, scan_series
from llm_lab.apps.dashboard.design import (
    DesignItem,
    default_design,
    design_issues,
    item_issues,
    salvage_design,
    to_core_query,
)
from llm_lab.apps.dashboard.edit import apply_edit, edit_issues
from llm_lab.apps.dashboard.pipeline import build_dashboard
from llm_lab.apps.dashboard.roles import salvage_roles, validate_roles
from llm_lab.apps.dashboard.score import score_run
from llm_lab.apps.dashboard.summary import summary_issues
from llm_lab.core.agent import RunLog
from llm_lab.core.llm import LLMReply, LLMTimings
from llm_lab.core.table import Table

START_DAY = date(2026, 7, 6)
SPIKE_DAY = START_DAY + timedelta(days=30)
TRUE_ROLES = {
    "tickets.접수일": "date",
    "tickets.티켓번호": "identifier",
    "tickets.채널": "dimension",
    "tickets.상담원ID": "identifier",
    "tickets.처리시간": "measure",
    "agents.상담원ID": "identifier",
    "agents.팀": "dimension",
}


def make_tables() -> dict[str, Table]:
    """Return a small two-table ticket dataset with a 4x spike of channel '채팅' on SPIKE_DAY."""
    generator = random.Random(3)
    rows = []
    ticket_number = 1
    for offset in range(70):
        day = START_DAY + timedelta(days=offset)
        for channel, base in (("전화", 30), ("채팅", 20)):
            count = base * (4 if channel == "채팅" and day == SPIKE_DAY else 1) + generator.randint(-2, 2)
            for _ in range(count):
                rows.append(
                    {
                        "접수일": day.strftime("%Y.%m.%d 09:00"),
                        "티켓번호": 500000 + ticket_number,
                        "채널": channel,
                        "상담원ID": 1001 + ticket_number % 5,
                        "처리시간": round(generator.uniform(5, 15), 1),
                    }
                )
                ticket_number += 1
    tickets = Table(name="tickets", columns=["접수일", "티켓번호", "채널", "상담원ID", "처리시간"], rows=rows)
    agents = Table(
        name="agents",
        columns=["상담원ID", "팀"],
        rows=[{"상담원ID": 1001 + index, "팀": f"{index % 2 + 1}팀"} for index in range(5)],
    )
    return {"agents": agents, "tickets": tickets}


def raw_kpi(title: str, agg: str, measure: str | None, filters: dict[str, str] | None = None) -> dict[str, Any]:
    """Return a KPI item as the LLM would write it."""
    return {"title": title, "table": "tickets", "measure": measure, "agg": agg, "filters": filters or {}}


def raw_chart(
    title: str, chart_type: str, agg: str, measure: str | None, group_by: list[str], time_column: str | None
) -> dict[str, Any]:
    """Return a chart item as the LLM would write it."""
    return {
        "title": title,
        "type": chart_type,
        "table": "tickets",
        "measure": measure,
        "agg": agg,
        "group_by": group_by,
        "time": {"column": time_column, "grain": "day"} if time_column else None,
        "filters": {},
    }


def good_design_answer() -> dict[str, Any]:
    """Return a design answer that passes every check."""
    return {
        "kpis": [raw_kpi("전체 티켓", "count", None), raw_kpi("평균 처리시간", "mean", "처리시간"), raw_kpi("채팅 건수", "count", None, {"채널": "채팅"})],
        "charts": [
            raw_chart("일별 티켓", "line", "count", None, [], "접수일"),
            raw_chart("채널별 일별 티켓", "line", "count", None, ["채널"], "접수일"),
            raw_chart("팀별 티켓", "bar", "count", None, ["agents.팀"], None),
            raw_chart("상담원별 평균 처리시간", "bar", "mean", "처리시간", ["상담원ID"], None),
        ],
    }


class FakeLLM:
    """Stand-in for LocalLLM that replays prepared JSON answers in order."""

    def __init__(self, answers: list[Any]) -> None:
        self.answers = list(answers)
        self.calls = 0

    def chat(self, messages: list[dict[str, str]], *, schema: Any = None, max_tokens: int = 0, temperature: float = 0.0, seed: int = 0) -> LLMReply:
        """Return the next prepared answer as a reply."""
        self.calls += 1
        data = self.answers.pop(0)
        return LLMReply(text=json.dumps(data, ensure_ascii=False), data=data, timings=LLMTimings(wall_seconds=0.01))


class RoleTests(unittest.TestCase):
    def test_correct_roles_pass(self) -> None:
        """True roles should raise no issue."""
        self.assertEqual(validate_roles(TRUE_ROLES, make_tables()), [])

    def test_objective_role_mistakes_are_reported(self) -> None:
        """A text column called measure and a non-date called date should be fed back; a missing date too."""
        roles = dict(TRUE_ROLES, **{"tickets.채널": "measure", "tickets.접수일": "text"})
        issues = "\n".join(validate_roles(roles, make_tables()))
        self.assertIn("tickets.채널", issues)
        self.assertIn("date 열이 없습니다", issues)
        wrong_date = "\n".join(validate_roles(dict(TRUE_ROLES, **{"tickets.처리시간": "date"}), make_tables()))
        self.assertIn("tickets.처리시간", wrong_date)

    def test_numeric_identifier_called_measure_is_not_caught_by_code(self) -> None:
        """Calling a numeric id a measure is the LLM's judgment call, so code should not flag it."""
        roles = dict(TRUE_ROLES, **{"tickets.상담원ID": "measure"})
        self.assertEqual(validate_roles(roles, make_tables()), [])

    def test_salvage_keeps_valid_llm_roles_and_marks_defaults(self) -> None:
        """After giving up, valid LLM roles stay and bad ones become code defaults marked as such."""
        roles = dict(TRUE_ROLES, **{"tickets.접수일": "measure"})
        salvaged = salvage_roles(roles, make_tables())
        self.assertEqual(salvaged["tickets.접수일"], ("date", "default"))
        self.assertEqual(salvaged["tickets.채널"], ("dimension", "llm"))


class DesignTests(unittest.TestCase):
    def test_good_design_passes(self) -> None:
        """A sensible design should have no issues."""
        self.assertEqual(design_issues(good_design_answer(), make_tables(), TRUE_ROLES), [])

    def test_role_misuse_is_reported(self) -> None:
        """Summing an identifier, a time axis on a non-date and a bar without group should each be caught."""
        tables = make_tables()
        cases = [
            (DesignItem("kpi", "티켓번호 합계", to_core_query(raw_kpi("x", "sum", "티켓번호"), kind="kpi")), "identifier"),
            (DesignItem("chart", "x", to_core_query(raw_chart("x", "line", "count", None, [], "채널"), kind="chart"), chart_type="line"), "date"),
            (DesignItem("chart", "x", to_core_query(raw_chart("x", "bar", "count", None, [], None), kind="chart"), chart_type="bar"), "group_by"),
            (DesignItem("chart", "x", to_core_query(raw_chart("x", "line", "count", None, ["티켓번호"], "접수일"), kind="chart"), chart_type="line"), "선이 너무 많습니다"),
            (DesignItem("chart", "x", to_core_query(raw_chart("x", "line", "count", None, ["채널"], "접수일") | {"filters": {"채널": "채팅"}}, kind="chart"), chart_type="line"), "계열이 하나만"),
        ]
        for item, expected in cases:
            with self.subTest(expected=expected):
                self.assertIn(expected, "\n".join(item_issues(item, tables, TRUE_ROLES)))

    def test_missing_filter_value_is_reported(self) -> None:
        """A filter value that does not exist should be reported with real examples."""
        item = DesignItem("kpi", "카톡", to_core_query(raw_kpi("카톡", "count", None, {"채널": "카톡"}), kind="kpi"))
        issues = "\n".join(item_issues(item, make_tables(), TRUE_ROLES))
        self.assertIn("'카톡'", issues)
        self.assertIn("채팅", issues)

    def test_salvage_keeps_valid_items_and_tops_up(self) -> None:
        """A failed design should keep its valid items, then reach the minimum counts with marked defaults."""
        answer = good_design_answer()
        answer["kpis"] = answer["kpis"][:1] + [raw_kpi("번호 평균", "mean", "티켓번호")]
        answer["charts"] = [raw_chart("팀별", "bar", "count", None, ["agents.팀"], None)]
        design, added = salvage_design(answer, make_tables(), TRUE_ROLES)
        self.assertGreaterEqual(len(design.kpis), 3)
        self.assertGreaterEqual(len(design.charts), 4)
        self.assertEqual(design.charts[0].chart_type, "line")
        self.assertGreater(added, 0)
        self.assertNotIn("번호 평균", [item.title for item in design.kpis])
        self.assertIn("default", {item.source for item in design.charts})

    def test_default_design_is_valid(self) -> None:
        """The code default design must itself pass the design checks."""
        design = default_design(make_tables(), TRUE_ROLES)
        for item in [*design.kpis, *design.charts]:
            with self.subTest(title=item.title):
                self.assertEqual(item_issues(item, make_tables(), TRUE_ROLES), [])


class AnomalyTests(unittest.TestCase):
    def make_series(self, values: list[float | None]) -> DailySeries:
        """Return a series on consecutive days from START_DAY."""
        return DailySeries(name="전체", group={}, days=[START_DAY + timedelta(days=index) for index in range(len(values))], values=values)

    def test_spike_and_drop_are_flagged(self) -> None:
        """A one-day spike and a one-day zero should be flagged with the right direction."""
        generator = random.Random(1)
        values: list[float | None] = [100 + generator.uniform(-5, 5) for _ in range(70)]
        values[30] = 400
        values[50] = 0
        flags = {flag.day: flag for flag in flag_unusual_days(self.make_series(values))}
        self.assertEqual(flags[START_DAY + timedelta(days=30)].direction, "up")
        self.assertEqual(flags[START_DAY + timedelta(days=50)].direction, "down")
        self.assertEqual(len(flags), 2)

    def test_quiet_series_has_no_flags(self) -> None:
        """Noise with a weekly pattern alone should not be flagged."""
        generator = random.Random(2)
        values: list[float | None] = [(60 if index % 7 >= 5 else 100) + generator.uniform(-5, 5) for index in range(70)]
        self.assertEqual(scan_series([self.make_series(values)])[0].flags, [])

    def test_two_week_shift_is_flagged_as_stretch(self) -> None:
        """A modest two-week level shift should appear as a 7-day-mean stretch covering those weeks."""
        generator = random.Random(4)
        values: list[float | None] = [100 * (1 + generator.uniform(-0.12, 0.12)) for _ in range(84)]
        for index in range(35, 49):
            values[index] = values[index] * 1.35
        flags = scan_series([self.make_series(values)])[0].flags
        stretches = [flag for flag in flags if flag.kind == "week"]
        self.assertTrue(stretches)
        self.assertLessEqual(stretches[0].first_day, START_DAY + timedelta(days=48))
        self.assertGreaterEqual(stretches[0].last_day, START_DAY + timedelta(days=35))

    def test_missing_days_become_zero_for_counts(self) -> None:
        """Count series should fill days without rows with 0 so a recording gap is visible."""
        rows = [{"period": "2026-07-06", "value": 5}, {"period": "2026-07-08", "value": 7}]
        series = build_daily_series(rows, group_column=None, agg="count")[0]
        self.assertEqual(series.values, [5.0, 0.0, 7.0])
        mean_series = build_daily_series(rows, group_column=None, agg="mean")[0]
        self.assertEqual(mean_series.values, [5.0, None, 7.0])


class SummaryTests(unittest.TestCase):
    FACTS = "- KPI 전체 티켓: 3510\n- 튀는 날:\n  - 2026-08-05 | 채널별 · 채팅 | 값 80 | 평소 20.5 | +290% (3.9배)"

    def test_numbers_from_facts_pass(self) -> None:
        """Numbers copied from the facts (also as '8월 5일' or rounded) should be accepted."""
        lines = ["8월 5일 채팅 문의가 80건으로 평소 20.5건의 3.9배였습니다.", "전체 티켓은 3510건입니다.", "평소 21건 수준입니다."]
        self.assertEqual(summary_issues({"lines": lines}, self.FACTS), [])

    def test_invented_numbers_and_foreign_script_fail(self) -> None:
        """A number not in the facts and Chinese characters should both be fed back."""
        lines = ["채팅이 7배 늘었습니다.", "전체 3510건.", "问题 없음"]
        issues = "\n".join(summary_issues({"lines": lines}, self.FACTS))
        self.assertIn("숫자 7", issues)
        self.assertIn("한자", issues)


class PipelineTests(unittest.TestCase):
    def test_full_run_with_fake_llm_writes_outputs_and_flags_spike(self) -> None:
        """A run with good fake answers should write all files and flag the planted chat spike."""
        tables = make_tables()
        facts_holder: dict[str, str] = {}
        llm = FakeLLM([TRUE_ROLES, good_design_answer(), {"lines": ["채팅 문의가 튀었습니다.", "전체 흐름은 고릅니다.", "팀별 차이는 작습니다."]}])
        with tempfile.TemporaryDirectory() as folder:
            log = RunLog("dashboard", "test", "fake", out_dir=Path(folder))
            outcome = build_dashboard(tables, llm, log, dataset_name="test", model_name="fake")
            for name in ("dashboard.html", "spec.json", "result.json", "log.jsonl"):
                self.assertTrue((Path(folder) / name).exists(), name)
            html_text = outcome.html_path.read_text(encoding="utf-8")
            facts_holder["html"] = html_text
        result = outcome.result
        self.assertEqual(result["fallbacks"], [])
        self.assertEqual(result["valid_chart_count"], 4)
        self.assertTrue(any(record["series"] == "채팅" and record["date"] == SPIKE_DAY.isoformat() for record in result["anomalies"]))
        self.assertIn("<circle", facts_holder["html"])
        self.assertNotIn("LLM 실패", facts_holder["html"])
        self.assertEqual(llm.calls, 3)

    def test_llm_that_never_passes_falls_back_and_is_marked(self) -> None:
        """When every answer is bad, each step should fall back to code defaults and say so in the HTML."""
        bad_roles = dict(TRUE_ROLES, **{"tickets.접수일": "measure", "tickets.채널": "measure"})
        bad_design = {"kpis": [raw_kpi("번호 합계", "sum", "티켓번호")], "charts": []}
        bad_summary = {"lines": ["채팅이 99배", "둘", "셋"]}
        llm = FakeLLM([bad_roles] * 3 + [bad_design] * 3 + [bad_summary] * 3)
        with tempfile.TemporaryDirectory() as folder:
            log = RunLog("dashboard", "test", "fake", out_dir=Path(folder))
            outcome = build_dashboard(make_tables(), llm, log, dataset_name="test", model_name="fake")
            html_text = outcome.html_path.read_text(encoding="utf-8")
        result = outcome.result
        self.assertEqual(len(result["fallbacks"]), 3)
        self.assertIn("LLM 실패 → 기본값", html_text)
        self.assertEqual(result["roles"]["tickets.접수일"], {"role": "date", "source": "default"})
        self.assertGreaterEqual(result["chart_count"], 4)
        self.assertEqual(result["llm_chart_count"], 0)
        self.assertEqual(llm.calls, 9)


class EditTests(unittest.TestCase):
    def test_edit_removes_and_adds_with_checks(self) -> None:
        """An edit should drop numbered items, add checked ones, and reject bad numbers or misuse."""
        tables = make_tables()
        design, _ = salvage_design(good_design_answer(), tables, TRUE_ROLES)
        good_edit = {"remove_kpis": [], "remove_charts": [3], "add_kpis": [], "add_charts": [raw_chart("채팅 일별", "line", "count", None, [], "접수일") | {"filters": {"채널": "채팅"}}]}
        self.assertEqual(edit_issues(good_edit, design, tables, TRUE_ROLES), [])
        edited = apply_edit(design, good_edit)
        self.assertEqual([item.title for item in edited.charts][-1], "채팅 일별")
        self.assertNotIn("팀별 티켓", [item.title for item in edited.charts])
        bad_edit = {"remove_kpis": [9], "remove_charts": [], "add_kpis": [raw_kpi("번호 평균", "mean", "티켓번호")], "add_charts": []}
        issues = "\n".join(edit_issues(bad_edit, design, tables, TRUE_ROLES))
        self.assertIn("[9]", issues)
        self.assertIn("identifier", issues)


class ScoreTests(unittest.TestCase):
    def test_score_counts_roles_events_and_unrelated_flags(self) -> None:
        """Scoring should match a flag by date, direction, aggregation and filter, and count the rest as unrelated."""
        answer_key = {
            "name": "test",
            "tables": {"tickets": {"columns": [{"name": "채널", "role": "dimension"}, {"name": "상담원ID", "role": "identifier"}]}},
            "events": [
                {"id": "E1", "title": "채팅 4배", "kind": "volume", "table": "tickets", "start": "2026-08-05", "end": "2026-08-05", "filter": {"채널": "채팅"}, "column": None, "measured_ratio": 4.0},
                {"id": "E2", "title": "상담원 처리시간", "kind": "metric", "table": "tickets", "start": "2026-09-01", "end": "2026-09-14", "filter": {"상담원ID": "1003"}, "column": "처리시간", "measured_ratio": 1.7},
                {"id": "E3", "title": "전체 누락", "kind": "drop", "table": "tickets", "start": "2026-10-01", "end": "2026-10-01", "filter": {}, "column": None, "measured_ratio": 0.0},
            ],
        }

        def flag(series: str, group: dict[str, str], day: str, direction: str, agg: str = "count") -> dict[str, Any]:
            return {"chart_title": "차트", "table": "tickets", "measure": None, "agg": agg, "filters": {}, "group": group, "series": series,
                    "kind": "day", "date": day, "start": day, "end": day, "value": 1, "baseline": 1, "change_percent": 300.0, "z": 9.0, "direction": direction}

        result = {
            "model": "fake",
            "roles": {"tickets.채널": {"role": "dimension", "source": "llm"}, "tickets.상담원ID": {"role": "measure", "source": "llm"}},
            "anomalies": [
                flag("채팅", {"채널": "채팅"}, "2026-08-05", "up"),
                flag("전체", {}, "2026-09-03", "up"),
                flag("전체", {}, "2026-10-01", "down"),
                flag("전체", {}, "2026-07-20", "up"),
            ],
            "summary": ["9월 3일 상담원 1003 처리시간이 길었습니다.", "둘", "셋"],
            "timings": {"llm_calls": 3, "total_seconds": 1.0},
        }
        with tempfile.TemporaryDirectory() as folder:
            run_dir = Path(folder) / "run"
            dataset_dir = Path(folder) / "data"
            run_dir.mkdir()
            (dataset_dir / "answer").mkdir(parents=True)
            (run_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            (dataset_dir / "answer" / "answer_key.json").write_text(json.dumps(answer_key, ensure_ascii=False), encoding="utf-8")
            score = score_run(run_dir, dataset_dir)
        self.assertEqual((score["role_correct"], score["role_total"]), (1, 2))
        events = {row["id"]: row for row in score["events"]}
        self.assertTrue(events["E1"]["by_chart"])
        self.assertFalse(events["E2"]["by_chart"])
        self.assertTrue(events["E2"]["by_summary"])
        self.assertTrue(events["E3"]["by_chart"])
        self.assertEqual(score["events_revealed"], 3)
        self.assertEqual(score["unrelated_flags"], 1)


if __name__ == "__main__":
    unittest.main()
