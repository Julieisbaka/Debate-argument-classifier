import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from label_tags import (
    count_valid_output_lines,
    extract_label,
    classify_gemini,
    classify_opencode,
    classify_groq,
    load_env_file,
    SYSTEM_PROMPT,
    user_prompt,
    verify_output_prefix,
)


class LabelTagsTests(unittest.TestCase):
    def test_prompt_names_current_tag_and_context_fields(self) -> None:
        self.assertIn('tag in the "current" field', SYSTEM_PROMPT)
        prompt = user_prompt(
            {
                "text": "Nuclear war destroys civilization.",
                "previous": "The plan causes escalation.",
                "next": None,
            }
        )
        self.assertIn('"current"', prompt)
        self.assertIn('"previous"', prompt)
        self.assertIn('"next"', prompt)

    def test_extract_label_accepts_only_valid_labels(self) -> None:
        self.assertEqual(extract_label('{"label":"Impact"}'), "Impact")
        self.assertEqual(
            extract_label('```json\n{"label":"Plantext"}\n```'), "Plantext"
        )
        self.assertEqual(extract_label("{label:Other}"), "Other")
        self.assertEqual(
            extract_label('{"label":"Impact"}\n@1@'),
            "Impact",
        )
        self.assertEqual(extract_label("Unique"), "Unique")
        self.assertEqual(extract_label('{"label":"Poor Data"}'), "Poor Data")
        with self.assertRaises(ValueError):
            extract_label("Not a label")

    def test_output_count_and_prefix_verification(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.jsonl"
            output_path = root / "output.jsonl"
            records = [
                {
                    "text": "The plan solves",
                    "previous": None,
                    "next": "Solvency evidence",
                },
                {
                    "text": "Economic impact",
                    "previous": "The plan solves",
                    "next": None,
                },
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

    def test_env_api_name_is_loaded_without_hardcoding(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            env_path.write_text('API="test-key"\nOTHER=value\n', encoding="utf-8")
            values = load_env_file(env_path)
            self.assertEqual(values["API"], "test-key")

    def test_groq_response_is_parsed(self) -> None:
        record = {
            "text": "The plan cuts healthcare costs.",
            "previous": None,
            "next": "Lower costs prevent fiscal collapse.",
        }
        response = {
            "choices": [
                {"message": {"content": '{"label":"Link"}'}}
            ]
        }
        with patch("label_tags.post_json", return_value=response) as post:
            label = classify_groq(
                "https://api.groq.com/openai/v1/chat/completions",
                "openai/gpt-oss-120b",
                record,
                "test-key",
            )

        self.assertEqual(label, "Link")
        payload = post.call_args.args[1]
        self.assertEqual(payload["model"], "openai/gpt-oss-120b")
        self.assertEqual(payload["response_format"], {"type": "json_object"})

    def test_opencode_cli_output_is_parsed(self) -> None:
        completed = Mock()
        completed.returncode = 0
        completed.stderr = ""
        completed.stdout = (
            '{"type":"text","part":{"text":"{\\"label\\":\\"Poor Data\\"}"}}\n'
        )
        record = {
            "text": "1---MONOPSONY POWER.",
            "previous": None,
            "next": None,
        }

        with patch("label_tags.subprocess.run", return_value=completed), patch(
            "label_tags.find_npx",
            return_value="npx.cmd",
        ):
            label = classify_opencode(
                "opencode/nemotron-3.5-lightning-free",
                record,
            )

        self.assertEqual(label, "Poor Data")

    def test_gemini_native_response_is_parsed_and_api_key_is_header(self) -> None:
        record = {
            "text": "The plan solves climate change.",
            "previous": None,
            "next": None,
        }
        response = {
            "candidates": [{"content": {"parts": [{"text": '{"label":"Impact"}'}]}}]
        }
        with patch("label_tags.post_json", return_value=response) as post:
            label = classify_gemini(
                "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                "gemini-3.5-flash-lite",
                record,
                "test-key",
            )

        self.assertEqual(label, "Impact")
        args = post.call_args
        self.assertIn("gemini-3.5-flash-lite", args.args[0])
        self.assertEqual(args.args[3], {"x-goog-api-key": "test-key"})


if __name__ == "__main__":
    unittest.main()
