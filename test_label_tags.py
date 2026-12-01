import json
import tempfile
import unittest
from pathlib import Path

from label_tags import (
    VALID_LABELS,
    count_valid_output_lines,
    extract_label,
    verify_output_prefix,
)


class LabelTagsTests(unittest.TestCase):
    def test_extract_label_accepts_only_valid_labels(self) -> None:
        self.assertEqual(extract_label('{"label":"Impact"}'), "Impact")
        self.assertEqual(extract_label("```json\n{\"label\":\"Plantext\"}\n```"), "Plantext")
        self.assertEqual(extract_label("Unique"), "Unique")
        with self.assertRaises(ValueError):
            extract_label("Not a label")

    def test_output_count_and_prefix_verification(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.jsonl"
            output_path = root / "output.jsonl"
            records = [
                {"text": "The plan solves", "previous": None, "next": "Solvency evidence"},
                {"text": "Economic impact", "previous": "The plan solves", "next": None},
            ]
            input_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            labeled = [dict(record, label="Plantext") for record in records]
            output_path.write_text(
                "".join(json.dumps(record) + "\n" for record in labeled),
                encoding="utf-8",
            )

            self.assertEqual(count_valid_output_lines(output_path), 2)
            verify_output_prefix(input_path, output_path, 2)
            labeled[1]["text"] = "Different text"
            output_path.write_text(
                "".join(json.dumps(record) + "\n" for record in labeled),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                verify_output_prefix(input_path, output_path, 2)

    def test_partial_final_checkpoint_line_is_discarded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "output.jsonl"
            complete = {
                "text": "A complete tag",
                "previous": None,
                "next": None,
                "label": "Other",
            }
            output_path.write_text(
                json.dumps(complete) + "\n" + '{"text":"partial"',
                encoding="utf-8",
            )

            self.assertEqual(count_valid_output_lines(output_path), 1)
            self.assertTrue(output_path.read_text(encoding="utf-8").endswith("\n"))


if __name__ == "__main__":
    unittest.main()
