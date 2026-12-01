import json
import tempfile
import unittest
from pathlib import Path

from docx import Document

from debate_tag_parser import main


class DebateTagParserTests(unittest.TestCase):
    def make_document(self, path: Path) -> None:
        document = Document()
        document.add_heading("First Argument", level=1)

        first = document.add_paragraph()
        first.add_run("The plan solves.").bold = True
        document.add_paragraph("Evidence that is not a tag.")
        second = document.add_paragraph()
        second.add_run("No material disadvantage.").bold = True

        document.add_heading("Second Argument", level=1)
        third = document.add_paragraph()
        third.add_run("Kritic alternative fails.").bold = True
        document.save(path)

    def test_neighbors_do_not_cross_heading_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sample.docx"
            output = root / "tags.jsonl"
            self.make_document(source)

            self.assertEqual(main([str(source), "-o", str(output)]), 0)
            records = [
                json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()
            ]

            self.assertEqual([record["text"] for record in records], [
                "The plan solves.",
                "No material disadvantage.",
                "Kritic alternative fails.",
            ])
            self.assertIsNone(records[0]["previous"])
            self.assertEqual(records[0]["next"], "No material disadvantage.")
            self.assertEqual(records[1]["previous"], "The plan solves.")
            self.assertIsNone(records[1]["next"])
            self.assertIsNone(records[2]["previous"])
            self.assertIsNone(records[2]["next"])
            self.assertTrue(records[2]["start_of_block"])
            self.assertTrue(records[2]["end_of_block"])

    def test_explicit_end_marker_stops_context(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sample.docx"
            output = root / "tags.jsonl"
            document = Document()
            for text in ("First tag", "END_OF_BLOCK", "Second tag"):
                paragraph = document.add_paragraph()
                paragraph.add_run(text).bold = True
            document.save(source)

            main([str(source), "-o", str(output)])
            records = [
                json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()
            ]

            self.assertEqual(len(records), 2)
            self.assertIsNone(records[0]["next"])
            self.assertIsNone(records[1]["previous"])


if __name__ == "__main__":
    unittest.main()
