"""VOC 분류 앱 단위 시험. 표준 라이브러리 unittest와 가짜 LLM만 쓴다(D-006). 실행: `python -m unittest discover -s tests -t .`"""

from __future__ import annotations

import csv
import json
import os
import re
import tempfile
import unittest
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

from llm_lab.apps.voc import pipeline
from llm_lab.apps.voc.classify import Sample, VocItem, classify_items
from llm_lab.apps.voc.cloud import CloudError, CostAssumptions, ModelPrice, cost_table, estimate_tokens, load_prices, real_cloud_allowed
from llm_lab.apps.voc.labels import Labels, batch_schema, keyword_types, rule_flag, validate_batch_reply
from llm_lab.apps.voc.pipeline import load_voc_items, route_tiers, run_voc
from llm_lab.apps.voc.report import SCORE_START, write_outputs
from llm_lab.apps.voc.router import RouterError, compute_flags, next_tier_decision, parse_signals
from llm_lab.apps.voc.score import CLOUD_UNKNOWN, score_run, write_score
from llm_lab.core.agent import RunLog
from llm_lab.core.llm import LLMReply, LLMTimings

ITEM_PATTERN = re.compile(r"^(\d+)\. (.*)$")

# 본문 → 정답 (유형, 감정, 긴급도, 애매여부)
TOY_ITEMS = [
    ("배송이 아직 안 왔어요. 급합니다!", ("배송", "부정", "높음", "명확")),
    ("사이즈 교환하고 싶어요.", ("교환반품", "중립", "보통", "명확")),
    ("환불이 아직 안 들어왔어요. 정말 실망스럽네요.", ("환불", "부정", "보통", "명확")),
    ("비밀번호 재설정 메일이 안 와요.", ("계정", "중립", "보통", "명확")),
    ("배송이 늦어서 취소하고 환불받고 싶어요.", ("환불", "부정", "보통", "애매")),
    ("이 패딩 재입고 일정이 있나요? 늘 잘 이용하고 있어요.", ("상품", "긍정", "낮음", "명확")),
]


def toy_answer(text: str) -> tuple[str, str, str, int]:
    """Return what a decent fake model says: right on clear items, 배송 on the ambiguous refund item."""
    for item_text, (type_label, sentiment, urgency, ambiguity) in TOY_ITEMS:
        if item_text == text:
            if ambiguity == "애매":
                return "배송", sentiment, urgency, 4
            return type_label, sentiment, urgency, 5
    return "상품", "중립", "보통", 3


class FakeBatchLLM:
    """Answer a numbered batch prompt with one row per item, using a per-text answer function."""

    def __init__(self, answer: Callable[[str], tuple[str, str, str, int]], *, broken_calls: int = 0) -> None:
        self.answer = answer
        self.broken_calls = broken_calls
        self.calls = 0
        self.temperatures: list[float] = []

    def chat(self, messages: list[dict[str, str]], *, schema: Any = None, max_tokens: int = 512, temperature: float = 0.2, seed: int = 7) -> LLMReply:
        """Return scripted rows; the first broken_calls replies drop the last row to simulate a bad batch."""
        self.calls += 1
        self.temperatures.append(temperature)
        user_text = next(message["content"] for message in messages if message["role"] == "user")
        rows = []
        for line in user_text.splitlines():
            match = ITEM_PATTERN.match(line)
            if match:
                type_label, sentiment, urgency, confidence = self.answer(match.group(2))
                rows.append({"번호": int(match.group(1)), "유형": type_label, "감정": sentiment, "긴급도": urgency, "확신": confidence})
        if self.calls <= self.broken_calls:
            rows = rows[:-1]
        payload = {"r": rows}
        return LLMReply(text=json.dumps(payload, ensure_ascii=False), data=payload, timings=LLMTimings(predicted_tokens=20 * len(rows), wall_seconds=0.01))


def make_dataset(root: Path) -> Path:
    """Write a toy VOC dataset: input/voc.csv without labels and answer/hidden_voc.csv with them."""
    dataset_dir = root / "voc_toy"
    (dataset_dir / "input").mkdir(parents=True)
    (dataset_dir / "answer").mkdir()
    with (dataset_dir / "input" / "voc.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["접수일시", "문의번호", "본문"])
        for index, (text, _) in enumerate(TOY_ITEMS):
            writer.writerow([f"2026-10-0{index + 1} 09:00", f"VOC-{index + 1}", text])
    with (dataset_dir / "answer" / "hidden_voc.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["문의번호", "문의유형", "감정", "긴급도", "애매여부"])
        for index, (_, labels) in enumerate(TOY_ITEMS):
            writer.writerow([f"VOC-{index + 1}", *labels])
    answer_key = {"tables": {"voc": {"hidden_file": "answer/hidden_voc.csv"}}}
    (dataset_dir / "answer" / "answer_key.json").write_text(json.dumps(answer_key), encoding="utf-8")
    return dataset_dir


def tier_opener(fakes: dict[str, FakeBatchLLM]) -> Callable[[str], Any]:
    """Return an open_tier function that yields the fake model for each tier instead of starting a server."""

    @contextmanager
    def open_tier(tier: str) -> Iterator[FakeBatchLLM]:
        yield fakes[tier]

    return open_tier


class LabelTests(unittest.TestCase):
    def test_schema_fixes_count_and_enums(self) -> None:
        """The batch schema should demand exactly N rows with enum labels and no reason field."""
        schema = batch_schema(5)
        rows = schema["properties"]["r"]
        self.assertEqual((rows["minItems"], rows["maxItems"]), (5, 5))
        self.assertEqual(rows["items"]["properties"]["번호"]["enum"], [1, 2, 3, 4, 5])
        self.assertIn("교환반품", rows["items"]["properties"]["유형"]["enum"])
        self.assertFalse(rows["items"]["additionalProperties"])

    def test_validation_finds_missing_and_repeated_numbers(self) -> None:
        """A reply that repeats one number and skips another should get both issues back."""
        row = {"유형": "배송", "감정": "중립", "긴급도": "보통", "확신": 4}
        issues = validate_batch_reply({"r": [{"번호": 1, **row}, {"번호": 1, **row}]}, 2)
        self.assertTrue(any("두 번" in issue for issue in issues))
        self.assertTrue(any("[2]번" in issue for issue in issues))
        self.assertEqual(validate_batch_reply({"r": [{"번호": 1, **row}, {"번호": 2, **row}]}, 2), [])

    def test_rule_flags_two_types_or_mismatch(self) -> None:
        """The code rule should fire on texts hinting two types or a type the model did not pick."""
        self.assertEqual(keyword_types("배송이 늦어서 환불받고 싶어요"), ["배송", "환불"])
        self.assertTrue(rule_flag("배송이 늦어서 환불받고 싶어요", Labels("환불", "중립", "보통")))
        self.assertTrue(rule_flag("비밀번호를 잊었어요", Labels("배송", "중립", "보통")))
        self.assertFalse(rule_flag("비밀번호를 잊었어요", Labels("계정", "중립", "보통")))
        self.assertFalse(rule_flag("안녕하세요", None))


class RouterTests(unittest.TestCase):
    def test_signals_always_include_invalid(self) -> None:
        """Signal specs should be normalized with invalid first and reject unknown names."""
        self.assertEqual(parse_signals("rule+disagree_type").names, ("invalid", "disagree_type", "rule"))
        self.assertTrue(parse_signals("disagree").needs_two_samples)
        with self.assertRaises(RouterError):
            parse_signals("magic")

    def test_flags_from_two_samples(self) -> None:
        """Different second-sample labels should raise disagree; a type change should raise disagree_type too."""
        first = Sample(Labels("배송", "중립", "보통"), confidence=5)
        same_type = Sample(Labels("배송", "부정", "보통"), confidence=4)
        other_type = Sample(Labels("환불", "중립", "보통"), confidence=2)
        flags = compute_flags([first, same_type], "택배가 안 와요")
        self.assertTrue(flags["disagree"])
        self.assertFalse(flags["disagree_type"])
        self.assertFalse(flags["lowconf"])
        self.assertTrue(compute_flags([first, other_type], "택배가 안 와요")["disagree_type"])
        self.assertTrue(compute_flags([Sample(None)], "x")["invalid"])

    def test_upper_tier_needs_agreement(self) -> None:
        """A higher tier is accepted only when its type matches a lower-tier sample (or the lower tier was invalid)."""
        lower = [Sample(Labels("배송", "중립", "보통"), 5), Sample(Labels("환불", "중립", "보통"), 4)]
        self.assertTrue(next_tier_decision({}, [Sample(Labels("환불", "부정", "높음"), 3)], lower).accepted)
        rejected = next_tier_decision({}, [Sample(Labels("계정", "중립", "보통"), 5)], lower)
        self.assertEqual((rejected.accepted, rejected.reasons), (False, ["models_disagree"]))
        self.assertTrue(next_tier_decision({}, [Sample(Labels("계정", "중립", "보통"), 5)], [Sample(None)]).accepted)


class ClassifyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log = RunLog("voc", "toy", "fake", out_dir=Path(self.temp_dir.name) / "run")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_shuffled_batches_map_back_to_ids(self) -> None:
        """Answers should land on the right item ids even when the batch order is shuffled."""
        items = [VocItem(f"V{index}", "", text) for index, (text, _) in enumerate(TOY_ITEMS)]
        samples = classify_items(FakeBatchLLM(toy_answer), items, log=self.log, step="t", batch_size=4, shuffle_seed=3)
        self.assertEqual(samples["V3"].labels, Labels("계정", "중립", "보통"))
        self.assertEqual(samples["V4"].labels.type, "배송")
        self.assertEqual(len(samples), len(items))

    def test_bad_batch_is_retried_then_salvaged(self) -> None:
        """A batch missing a row should be asked again; if it stays broken, valid rows survive and the rest are invalid."""
        items = [VocItem(f"V{index}", "", text) for index, (text, _) in enumerate(TOY_ITEMS[:3])]
        recovered = classify_items(FakeBatchLLM(toy_answer, broken_calls=1), items, log=self.log, step="t", batch_size=3)
        self.assertTrue(all(sample.valid and sample.retried for sample in recovered.values()))
        broken = classify_items(FakeBatchLLM(toy_answer, broken_calls=99), items, log=self.log, step="t", batch_size=3)
        self.assertEqual([sample.valid for sample in broken.values()], [True, True, False])


class CloudTests(unittest.TestCase):
    def test_cost_table_math(self) -> None:
        """Cost should follow calls x overhead + chars x ratio for input, and items x tokens for output."""
        assumptions = CostAssumptions(tokens_per_char=1.0, system_overhead_tokens=100, items_per_call=2, output_tokens_per_item=10)
        self.assertEqual(estimate_tokens(["abcd", "ef", "g"], assumptions), (2 * 100 + 7, 30))
        price = ModelPrice("m", "M", 1.0, 2.0)
        table = cost_table(["abcd"], ["abcd", "ef", "g", "hh"], prices=[price], assumptions=assumptions)
        row = table["rows"][0]
        self.assertAlmostEqual(row["escalated_usd"], (104 * 1.0 + 10 * 2.0) / 1_000_000)
        self.assertGreater(row["saving_percent"], 0)
        self.assertIn("2026-11-03", table["price_source"])

    def test_price_file_errors_are_korean(self) -> None:
        """A broken price file should raise CloudError with an example in the message."""
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "prices.json"
            path.write_text("[{\"model_id\": \"x\"}]", encoding="utf-8")
            with self.assertRaises(CloudError) as caught:
                load_prices(path)
        self.assertIn("가격 파일", caught.exception.user_message)

    def test_real_cloud_needs_flag_and_key(self) -> None:
        """Real calls need both --allow-cloud and the environment key; either alone stays simulated."""
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-placeholder"}, clear=False):
            self.assertFalse(real_cloud_allowed(False)[0])
            self.assertTrue(real_cloud_allowed(True)[0])
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(real_cloud_allowed(True)[0])


class PipelineAndScoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.dataset_dir = make_dataset(self.root)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def run_route(self, route: str, signal: str, fakes: dict[str, FakeBatchLLM], *, samples: int = 1) -> tuple[Path, dict[str, Any]]:
        """Run the pipeline with fake tiers and write the output files; return (run_dir, result)."""
        run_dir = self.root / f"run_{route}_{signal}"
        log = RunLog("voc", "voc_toy", "fake", out_dir=run_dir)
        result = run_voc(
            self.dataset_dir, route=route, signals=parse_signals(signal), open_tier=tier_opener(fakes), log=log,
            model_names={tier: f"fake-{tier}" for tier in fakes}, batch_size=4, first_tier_samples=samples,
        )
        write_outputs(run_dir, result)
        return run_dir, result

    def test_loader_reads_input_only(self) -> None:
        """Items should come from input/voc.csv with the body text and id, never the label columns."""
        items = load_voc_items(self.dataset_dir, limit=4)
        self.assertEqual([item.item_id for item in items], ["VOC-1", "VOC-2", "VOC-3", "VOC-4"])
        self.assertTrue(items[0].text.startswith("배송이"))
        self.assertEqual(route_tiers("cascade"), ("2B", "4B"))

    def test_cascade_escalates_rule_items_and_simulates_cloud(self) -> None:
        """With the rule signal the two-type item goes to 4B; when 4B disagrees with 2B it ends at the simulated cloud."""
        fake_2b = FakeBatchLLM(toy_answer)
        fake_4b = FakeBatchLLM(lambda text: ("환불", "부정", "보통", 5) if "환불" in text else toy_answer(text))
        with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-placeholder"}), mock.patch.object(pipeline, "ClaudeClassifier") as claude:
            run_dir, result = self.run_route("cascade", "rule", {"2B": fake_2b, "4B": fake_4b})
        claude.assert_not_called()
        self.assertEqual(result["cloud"]["mode"], "simulated")
        by_id = {item["id"]: item for item in result["items"]}
        self.assertEqual(by_id["VOC-5"]["final_tier"], "cloud")
        self.assertEqual(by_id["VOC-5"]["tiers"]["2B"]["reasons"], ["rule"])
        self.assertEqual(by_id["VOC-5"]["tiers"]["4B"]["reasons"], ["models_disagree"])
        self.assertEqual(result["counts"]["cloud"], 1)
        self.assertAlmostEqual(result["local_share"], round(5 / 6, 4))
        self.assertEqual(fake_4b.calls, 1)
        for name in ("classified.csv", "escalated.csv", "report.html", "result.json", "log.jsonl"):
            self.assertTrue((run_dir / name).exists(), name)
        with (run_dir / "escalated.csv").open(encoding="utf-8-sig", newline="") as handle:
            escalated_rows = list(csv.DictReader(handle))
        self.assertEqual([row["문의번호"] for row in escalated_rows], ["VOC-5"])

    def test_two_samples_use_shuffle_and_higher_temperature(self) -> None:
        """A self-consistency signal should ask twice, the second time warmer."""
        fake_2b = FakeBatchLLM(toy_answer)
        _, result = self.run_route("local-2B", "disagree_type", {"2B": fake_2b})
        self.assertEqual(result["first_tier_samples"], 2)
        self.assertIn(0.7, fake_2b.temperatures)
        self.assertEqual(result["counts"], {"2B": 6, "cloud": 0})

    def test_score_reports_local_share_accuracy_and_sweep(self) -> None:
        """Scoring should give local accuracy, escalation precision, the signal sweep and leave cloud accuracy unknown."""
        fakes = {"2B": FakeBatchLLM(toy_answer), "4B": FakeBatchLLM(lambda text: ("계정", "중립", "보통", 5))}
        run_dir, _ = self.run_route("cascade", "rule", fakes)
        score = score_run(run_dir, self.dataset_dir)
        self.assertAlmostEqual(score["local_share"], round(5 / 6, 4))
        self.assertEqual(score["accuracy"], 1.0)
        self.assertEqual(score["escalation_precision"], 1.0)
        self.assertEqual(score["first_tier_baseline"]["type"], round(5 / 6, 4))
        self.assertEqual(score["by_tier"]["cloud"]["note"], CLOUD_UNKNOWN)
        sweep = {row["signal"]: row for row in score["signal_sweep"]}
        self.assertEqual(sweep["없음(전부 로컬)"]["local_share"], 1.0)
        self.assertEqual(sweep["rule"]["escalated"], 1)
        self.assertEqual([row["group"] for row in score["ambiguity"]], ["명확", "애매"])
        write_score(run_dir, score)
        page = (run_dir / "report.html").read_text(encoding="utf-8")
        self.assertIn(SCORE_START, page)
        self.assertIn("로컬에서 끝낸 비율 vs 그 정확도", page)
        self.assertNotIn("아직 채점하지 않았습니다", page)


if __name__ == "__main__":
    unittest.main()
