import json
import tempfile
import unittest
from pathlib import Path

from docx import Document

from debate_tag_parser import main, quality_rejection_reason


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
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]

            self.assertEqual(
                [record["text"] for record in records],
                [
                    "The plan solves.",
                    "No material disadvantage.",
                    "Kritic alternative fails.",
                ],
            )
            self.assertIsNone(records[0]["previous"])
            self.assertEqual(records[0]["next"], "No material disadvantage.")
            self.assertEqual(records[1]["previous"], "The plan solves.")
            self.assertIsNone(records[1]["next"])
            self.assertIsNone(records[2]["previous"])
            self.assertIsNone(records[2]["next"])

    def test_heading_four_is_a_tag_inside_heading_three_block(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sample.docx"
            output = root / "tags.jsonl"
            document = Document()
            document.add_heading("1AC", level=1)
            document.add_heading("Advantage", level=2)
            document.add_heading("Costs", level=3)
            document.add_paragraph("Advantage 1 is costs.", style="Heading 4")
            document.add_paragraph("The impact turns the link.", style="Heading 4")
            document.save(source)

            main([str(source), "-o", str(output)])
            records = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]

            self.assertEqual(len(records), 2)
            self.assertEqual(records[0]["next"], "The impact turns the link.")
            self.assertEqual(records[1]["previous"], "Advantage 1 is costs.")

    def test_explicit_end_marker_stops_context(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sample.docx"
            output = root / "tags.jsonl"
            document = Document()
            for text in ("First argument tag", "END_OF_BLOCK", "Second argument tag"):
                paragraph = document.add_paragraph()
                paragraph.add_run(text).bold = True
            document.save(source)

            main([str(source), "-o", str(output)])
            records = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]

            self.assertEqual(len(records), 2)
            self.assertIsNone(records[0]["next"])
            self.assertIsNone(records[1]["previous"])

    def test_punctuation_only_formatting_is_not_a_tag(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sample.docx"
            output = root / "tags.jsonl"
            document = Document()
            document.add_heading("Argument", level=1)
            artifact = document.add_paragraph()
            artifact.add_run(";").bold = True
            document.add_paragraph("A real tag", style="Heading 4")
            document.save(source)

            main([str(source), "-o", str(output)])
            records = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]

            self.assertEqual([record["text"] for record in records], ["A real tag"])

    def test_short_current_tag_is_removed_but_short_neighbors_remain(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sample.docx"
            output = root / "tags.jsonl"
            document = Document()
            document.add_heading("Argument", level=1)
            for text in ("A", "A retained current tag", "B"):
                document.add_paragraph(text, style="Heading 4")
            document.save(source)

            main([str(source), "-o", str(output)])
            records = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]

            self.assertEqual(
                [record["text"] for record in records], ["A retained current tag"]
            )
            self.assertEqual(records[0]["previous"], "A")
            self.assertEqual(records[0]["next"], "B")

    def test_duplicate_detection_uses_the_complete_context(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "tags.jsonl"
            for name in ("one.docx", "two.docx", "three.docx"):
                document = Document()
                document.add_heading("Argument", level=1)
                near_duplicate = name == "two.docx"
                document.add_paragraph(
                    "Previos context one" if near_duplicate else "Previous context one",
                    style="Heading 4",
                )
                document.add_paragraph(
                    (
                        "Repeated curent argument"
                        if near_duplicate
                        else "Repeated current argument"
                    ),
                    style="Heading 4",
                )
                next_text = (
                    "Different ending entirely"
                    if name == "three.docx"
                    else ("Next contect one" if near_duplicate else "Next context one")
                )
                document.add_paragraph(next_text, style="Heading 4")
                document.save(root / name)

            main(
                [
                    str(root / "one.docx"),
                    str(root / "two.docx"),
                    str(root / "three.docx"),
                    "--dedupe-threshold",
                    "0.93",
                    "-o",
                    str(output),
                ]
            )
            records = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]

            repeated = [
                record
                for record in records
                if record["text"].startswith("Repeated cur")
            ]
            self.assertEqual(len(repeated), 2)

    def test_context_over_maximum_word_count_is_removed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "sample.docx"
            output = root / "tags.jsonl"
            document = Document()
            document.add_heading("Argument", level=1)
            document.add_paragraph(" ".join(["previous"] * 90), style="Heading 4")
            document.add_paragraph(" ".join(["current"] * 90), style="Heading 4")
            document.add_paragraph(" ".join(["next"] * 21), style="Heading 4")
            document.save(source)

            main([str(source), "-o", str(output)])
            records = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]

            self.assertEqual(len(records), 2)
            self.assertTrue(
                all(
                    set(record["text"].split()) <= {"previous", "next"}
                    for record in records
                )
            )

    def test_quality_filters_reject_non_speech_and_bad_character_data(self) -> None:
        self.assertEqual(
            quality_rejection_reason("<<<PARAGRAPH BREAKS RESUME>>>"),
            "non_speech",
        )
        self.assertEqual(
            quality_rejection_reason("(Do NOT read in round—background notes only)"),
            "non_speech",
        )
        self.assertEqual(
            quality_rejection_reason("우리는 애가를 지원 합니다."),
            "non_latin",
        )
        self.assertEqual(quality_rejection_reason("6ʹ × 1ʹ4ʺ"), "low_alphabetic")

    def test_citation_only_tag_is_rejected_without_rejecting_an_argument_with_url(
        self,
    ) -> None:
        self.assertEqual(
            quality_rejection_reason(
                "Smith 23 [Quarterly Journal, 2023] "
                "[https://example.test/article] vol. 12"
            ),
            "citation",
        )
        self.assertIsNone(
            quality_rejection_reason(
                "The plan solves the crisis because the author verifies the mechanism. "
                "See https://example.test for the supporting evidence."
            )
        )

    def test_current_tag_over_150_words_is_rejected(self) -> None:
        self.assertEqual(
            quality_rejection_reason(" ".join(["argument"] * 151)),
            "long_current",
        )


if __name__ == "__main__":
    unittest.main()
