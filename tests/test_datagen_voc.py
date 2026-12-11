"""데이터 공장의 숨긴 열(hidden)·글 조립(compose) 시험. 표준 라이브러리 unittest만 쓴다(D-006)."""

from __future__ import annotations

import copy
import csv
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
LABEL_COLUMNS = ["문의유형", "감정", "긴급도", "애매여부"]


def load_voc_blueprint() -> dict:
    """Return the VOC preset blueprint payload."""
    return json.loads((BLUEPRINT_DIR / "voc_tickets.json").read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a BOM CSV into dict rows."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class HiddenColumnTests(unittest.TestCase):
    def test_labels_go_to_answer_only(self) -> None:
        """Hidden label columns should be absent from input/ and present, joined by id, in answer/hidden_voc.csv."""
        dataset = generate_dataset(load_voc_blueprint())
        with tempfile.TemporaryDirectory() as temp_dir:
            out_dir = Path(temp_dir)
            manifest = write_dataset(dataset, out_dir, measurements=measure_events(dataset))
            input_rows = read_csv(out_dir / "input" / "voc.csv")
            hidden_rows = read_csv(out_dir / "answer" / "hidden_voc.csv")
            answer_key = json.loads((out_dir / "answer" / "answer_key.json").read_text(encoding="utf-8"))
        self.assertEqual(list(input_rows[0]), ["접수일시", "문의번호", "본문"])
        self.assertEqual(list(hidden_rows[0]), ["문의번호", *LABEL_COLUMNS])
        self.assertEqual([row["문의번호"] for row in input_rows], [row["문의번호"] for row in hidden_rows])
        self.assertIn("answer/hidden_voc.csv", [entry["path"] for entry in manifest["files"]])
        self.assertEqual(answer_key["tables"]["voc"]["hidden_file"], "answer/hidden_voc.csv")
        self.assertGreaterEqual(len(input_rows), 300)

    def test_hidden_id_column_is_rejected(self) -> None:
        """An id column cannot be hidden because it joins the answer to the input."""
        payload = load_voc_blueprint()
        payload["tables"][0]["columns"][0]["hidden"] = True
        with self.assertRaises(BlueprintError) as caught:
            normalize_blueprint(payload)
        self.assertIn("숨길 수 없습니다", caught.exception.user_message)

    def test_hidden_needs_an_id_column(self) -> None:
        """A table with hidden columns but no id column should be rejected."""
        payload = load_voc_blueprint()
        payload["tables"][0]["columns"] = payload["tables"][0]["columns"][1:]
        with self.assertRaises(BlueprintError) as caught:
            normalize_blueprint(payload)
        self.assertIn("id 열이 하나 있어야", caught.exception.user_message)


class ComposeTextTests(unittest.TestCase):
    def test_texts_are_varied_and_follow_labels(self) -> None:
        """Composed texts should be mostly unique and use the core sentence of their hidden type."""
        payload = load_voc_blueprint()
        dataset = generate_dataset(payload)
        rows = dataset.tables["voc"].rows
        self.assertGreater(len({row["본문"] for row in rows}) / len(rows), 0.9)
        core_part = payload["tables"][0]["columns"][-1]["compose"]["parts"][1]["pick"]
        for row in rows[:200]:
            cores = core_part[f"{row['문의유형']}|{row['애매여부']}"]
            self.assertTrue(any(core in row["본문"] for core in cores), row)

    def test_ambiguous_share_is_near_design(self) -> None:
        """About 15% of items should be marked ambiguous, as designed."""
        rows = generate_dataset(load_voc_blueprint()).tables["voc"].rows
        share = sum(1 for row in rows if row["애매여부"] == "애매") / len(rows)
        self.assertAlmostEqual(share, 0.15, delta=0.03)

    def test_missing_combination_is_reported(self) -> None:
        """A compose part keyed by two columns should list value combinations that have no snippets."""
        payload = load_voc_blueprint()
        del payload["tables"][0]["columns"][-1]["compose"]["parts"][1]["pick"]["환불|애매"]
        with self.assertRaises(BlueprintError) as caught:
            normalize_blueprint(payload)
        self.assertIn("환불|애매", caught.exception.user_message)

    def test_compose_by_must_come_earlier(self) -> None:
        """A compose part may only depend on columns defined before the text column."""
        payload = load_voc_blueprint()
        columns = payload["tables"][0]["columns"]
        columns.insert(1, columns.pop())
        with self.assertRaises(BlueprintError) as caught:
            normalize_blueprint(payload)
        self.assertIn("앞에 있어야", caught.exception.user_message)

    def test_same_seed_is_reproducible(self) -> None:
        """Generating the VOC preset twice should give identical texts and labels."""
        first = generate_dataset(copy.deepcopy(load_voc_blueprint())).tables["voc"].rows
        second = generate_dataset(copy.deepcopy(load_voc_blueprint())).tables["voc"].rows
        self.assertEqual(
            [(row["본문"], row["문의유형"]) for row in first], [(row["본문"], row["문의유형"]) for row in second]
        )


if __name__ == "__main__":
    unittest.main()
