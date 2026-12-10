"""데이터 공장 단위 시험. 표준 라이브러리 unittest만 쓴다(D-006). 실행: `python -m unittest discover -s tests`."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from llm_lab.datagen.blueprint import normalize_blueprint
from llm_lab.datagen.checks import measure_events
from llm_lab.datagen.generator import generate_dataset
from llm_lab.datagen.writer import write_dataset
from llm_lab.errors import BlueprintError

BLUEPRINT_DIR = Path(__file__).resolve().parents[1] / "blueprints"


def load_preset(name: str) -> dict:
    """Return a preset blueprint payload from the blueprints folder."""
    return json.loads((BLUEPRINT_DIR / f"{name}.json").read_text(encoding="utf-8"))


class BlueprintValidationTests(unittest.TestCase):
    def test_presets_pass_validation(self) -> None:
        """Every shipped preset blueprint should validate without issues."""
        for path in BLUEPRINT_DIR.glob("*.json"):
            with self.subTest(preset=path.name):
                normalize_blueprint(json.loads(path.read_text(encoding="utf-8")))

    def test_all_issues_are_reported_together(self) -> None:
        """A broken blueprint should list every problem in one Korean message for LLM feedback."""
        payload = load_preset("easy_sales")
        payload["name"] = "Bad Name"
        payload["tables"][0]["columns"][2]["kind"] = "colour"
        payload["events"][0]["filter"] = {"store": "Busan"}
        with self.assertRaises(BlueprintError) as caught:
            normalize_blueprint(payload)
        message = caught.exception.user_message
        self.assertIn("Bad Name", message)
        self.assertIn("'Busan'", message)
        self.assertIn("colour", message)
        self.assertNotIn("앞에 있어야", message, "a bad column kind must not cascade into a wrong order complaint")

    def test_event_inside_holdout_is_rejected(self) -> None:
        """An event overlapping the forecast holdout should be rejected so scoring stays clean."""
        payload = load_preset("easy_sales")
        payload["events"][0]["start"] = "2026-10-20"
        with self.assertRaises(BlueprintError) as caught:
            normalize_blueprint(payload)
        self.assertIn("예측 검증 구간", caught.exception.user_message)

    def test_factor_close_to_one_is_rejected(self) -> None:
        """An event whose factor is too close to 1 should be rejected as undetectable."""
        payload = load_preset("easy_sales")
        payload["events"][0]["factor"] = 1.1
        with self.assertRaises(BlueprintError):
            normalize_blueprint(payload)


class GenerationTests(unittest.TestCase):
    def test_same_seed_writes_identical_files(self) -> None:
        """Generating the same blueprint twice should produce byte-identical files."""
        payload = load_preset("cs_tickets")
        hashes = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as temp_dir:
                dataset = generate_dataset(copy.deepcopy(payload))
                manifest = write_dataset(dataset, Path(temp_dir), measurements=measure_events(dataset))
                hashes.append([file_entry["sha256"] for file_entry in manifest["files"]])
        self.assertEqual(hashes[0], hashes[1])

    def test_different_seed_changes_rows(self) -> None:
        """A different seed should change the generated rows."""
        first = generate_dataset(load_preset("easy_sales"))
        second = generate_dataset(load_preset("easy_sales"), seed=999)
        self.assertNotEqual(len(first.tables["sales"].rows), len(second.tables["sales"].rows))

    def test_all_preset_events_are_detectable(self) -> None:
        """Every planted event in the presets should be visible in the generated data."""
        for name in ("easy_sales", "cs_tickets", "hard_orders"):
            dataset = generate_dataset(load_preset(name))
            for measurement in measure_events(dataset):
                with self.subTest(preset=name, event=measurement["id"]):
                    self.assertTrue(measurement["detectable"], measurement)

    def test_holdout_rows_are_split_from_input(self) -> None:
        """Holdout rows should start exactly at the holdout date and never appear in the input rows."""
        dataset = generate_dataset(load_preset("easy_sales"))
        table = dataset.tables["sales"]
        last_input_date = max(row["_ts"].date() for row in table.rows)
        first_holdout_date = min(row["_ts"].date() for row in table.holdout_rows)
        self.assertEqual((first_holdout_date - last_input_date).days, 1)
        self.assertEqual(first_holdout_date.isoformat(), "2026-10-12")

    def test_answer_folder_is_separate_from_input(self) -> None:
        """Input CSVs should not include the answer key, blueprint or holdout rows."""
        dataset = generate_dataset(load_preset("cs_tickets"))
        with tempfile.TemporaryDirectory() as temp_dir:
            write_dataset(dataset, Path(temp_dir), measurements=measure_events(dataset))
            input_files = sorted(path.name for path in (Path(temp_dir) / "input").iterdir())
            answer_files = sorted(path.name for path in (Path(temp_dir) / "answer").iterdir())
        self.assertEqual(input_files, ["agents.csv", "tickets.csv"])
        self.assertEqual(answer_files, ["answer_key.json", "blueprint.json", "holdout_tickets.csv"])

    def test_numeric_ids_and_nulls_survive(self) -> None:
        """Numeric agent IDs should stay integers and blank satisfaction rates should be near the design."""
        dataset = generate_dataset(load_preset("cs_tickets"))
        rows = dataset.tables["tickets"].rows
        self.assertTrue(all(isinstance(row["상담원ID"], int) for row in rows))
        blank_rate = sum(1 for row in rows if row["만족도"] is None) / len(rows)
        self.assertAlmostEqual(blank_rate, 0.55, delta=0.02)


if __name__ == "__main__":
    unittest.main()
