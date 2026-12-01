#!/usr/bin/env python3
"""Add LLM-generated debate-tag classifications to a JSONL dataset."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterator

VALID_LABELS = (
    "Link",
    "Alternative",
    "Plantext",
    "Impact",
    "Unique",
    "Other",
    "Poor Data",
)
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

SYSTEM_PROMPT = """You classify one debate tag. Use only these labels:
- Link: links and internal links.
- Alternative: non-policy actions presented in a Kritik.
- Plantext: plan texts and counterplan texts.
- Impact: impacts and impact turns.
- Unique: uniqueness.
- Other: all remaining argument types.
- Poor Data: the current tag has little useful semantic information, is mainly
  numbering/formatting/citation/editorial text, or is not usable training data.

You must classify the tag in the "current" field. The "previous" and "next"
fields are neighboring context only. Previous or next may be null.
Do not classify the previous or next tag.

Decision rules:
1. Plantext only if the current tag is the policy or counterpolicy action
   itself, including an affirmative mandate or a neg counterplan text.
   Do not label a reason the plan works as Plantext.
2. Impact if the current tag states a terminal consequence, threat, harm,
   benefit, weighing claim, or impact turn. "Nuclear war risks extinction" is
   Impact. "Nuclear war is bad" is also Impact.
3. Link if the current tag is a causal mechanism connecting an action to an
   impact, or an explanation of how a plan/counterplan/alternative produces or
   prevents something. "Defense cuts cause reliance on nuclear weapons" is
   Link. "Single payer negotiates lower prices" is usually Link or Plantext
   solvency, not Impact.
4. Unique if the current tag is mainly a uniqueness/status-quo claim:
   "the impact is not happening now," "the trend is starting," "this is the
   first time."
5. Alternative if the current tag states or describes a non-policy action in
   a Kritik, such as a different way of acting or abandoning policy debate.
6. Poor Data if the current tag is only numbering, a heading, citation text,
   editor markup, a fragment, or otherwise has little classification signal.
7. Other if none of the six substantive categories fits. Other includes
   theory, topicality, evidence quality, framework, solvency cards, rebuttal,
   debate procedure, and uncertain mixed argument text.

Use Other more often than guessing a substantive category. Use Impact only
for consequences/terminal harms or benefits. Use Link for causal/mechanical
steps before terminal consequences. Use Plantext only for the actual action
text. Use Unique only for status-quo/uniqueness claims.

Examples:
{"previous":null,"current":"The United States federal government should establish
a single-payer health system.","next":null} -> {"label":"Plantext"}
{"previous":"The plan cuts defense spending.","current":"Defense cuts force
reliance on nuclear weapons.","next":"Nuclear war risks extinction."} ->
{"label":"Link"}
{"previous":"The plan causes nuclear escalation.","current":"Nuclear war
destroys civilization.","next":null} -> {"label":"Impact"}
{"previous":null,"current":"No nuclear war is occurring now.","next":null} ->
{"label":"Unique"}
{"previous":null,"current":"The alternative rejects the state and performs
mutual aid.","next":null} -> {"label":"Alternative"}
{"previous":"The plan solves.","current":"1---MONOPSONY POWER.","next":null} ->
{"label":"Poor Data"}
{"previous":null,"current":"The 2NR cannot add a counterinterpretation.","next":null}
-> {"label":"Other"}
Return exactly one JSON object with this shape:
{"label":"Link"}

The label must be one of: Link, Alternative, Plantext, Impact, Unique, Other,
Poor Data.
Do not add explanations or Markdown."""


def read_jsonl(path: Path) -> Iterator[tuple[int, dict[str, object]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: JSON record must be an object")
            yield line_number - 1, record


def count_valid_output_lines(path: Path) -> int:
    if not path.exists():
        return 0
    count = 0
    raw_lines = path.read_bytes().splitlines(keepends=True)
    if raw_lines and not raw_lines[-1].endswith((b"\n", b"\r")):
        candidate = raw_lines[-1].strip()
        try:
            json.loads(candidate)
            raw_lines[-1] = raw_lines[-1].rstrip(b"\r\n") + b"\n"
            path.write_bytes(b"".join(raw_lines))
        except json.JSONDecodeError:
            last_complete_end = sum(len(line) for line in raw_lines[:-1])
            path.write_bytes(path.read_bytes()[:last_complete_end])
            raw_lines = raw_lines[:-1]

    for line_number, raw_line in enumerate(raw_lines, start=1):
        if not raw_line.strip():
            continue
        record = json.loads(raw_line)
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_number}: JSON record must be an object")
        if set(("text", "previous", "next", "label")).issubset(record):
            if record["label"] not in VALID_LABELS:
                raise ValueError(
                    f"{path}:{line_number}: invalid label {record['label']!r}"
                )
            count += 1
        else:
            raise ValueError(
                f"{path}:{line_number}: output record has missing required fields"
            )
    return count


def verify_output_prefix(input_path: Path, output_path: Path, count: int) -> None:
    if count == 0:
        return
    input_records = list(read_jsonl(input_path))
    if count > len(input_records):
        raise ValueError(
            f"checkpoint has {count} records but input has only {len(input_records)}"
        )

    with output_path.open("r", encoding="utf-8") as handle:
        output_records = []
        for line in handle:
            if line.strip():
                output_records.append(json.loads(line))

    for index in range(count):
        _, source = input_records[index]
        checkpoint = output_records[index]
        for field in ("text", "previous", "next"):
            if checkpoint.get(field) != source.get(field):
                raise ValueError(
                    f"checkpoint/output mismatch at index {index} for field {field!r}; "
                    "use --start-from to resume at a different position"
                )


def user_prompt(record: dict[str, object]) -> str:
    return (
        "Classify this tag using the previous and next tags as context.\n"
        + json.dumps(
            {
                "previous": record.get("previous"),
                "current": record.get("text"),
                "next": record.get("next"),
            },
            ensure_ascii=False,
        )
    )


def extract_label(raw_content: str) -> str:
    content = raw_content.strip()
    content = re.sub(r"\s*@\d+@\s*$", "", content)
    content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.I)
    content = re.sub(r"\s*```$", "", content)

    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            label = parsed.get("label")
            if isinstance(label, str) and label in VALID_LABELS:
                return label
    except json.JSONDecodeError:
        pass

    match = re.search(
        r'"label"\s*:\s*"([^"]+)"',
        content,
        flags=re.I,
    )
    if match and match.group(1) in VALID_LABELS:
        return match.group(1)

    match = re.search(
        r"\blabel\s*[:=]\s*([A-Za-z]+(?:\s+[A-Za-z]+)?)",
        content,
        flags=re.I,
    )
    if match:
        label = match.group(1).strip()
        if label in VALID_LABELS:
            return label

    if content in VALID_LABELS:
        return content
    raise ValueError(f"model returned invalid label response: {raw_content[:300]!r}")


def load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def post_json(
    url: str,
    payload: dict[str, object],
    api_key: str | None,
    extra_headers: dict[str, str] | None = None,
) -> dict:
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)
    request = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))
    if not isinstance(result, dict):
        raise ValueError("LLM endpoint returned non-object JSON")
    return result


def classify_ollama(
    endpoint: str,
    model: str,
    record: dict[str, object],
) -> str:
    payload = {
        "model": model,
        "stream": False,
        "options": {"temperature": 0},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(record)},
        ],
    }
    response = post_json(endpoint, payload, None)
    message = response.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError(f"Ollama response missing message.content: {response}")
    return extract_label(message["content"])


def classify_openai(
    endpoint: str,
    model: str,
    record: dict[str, object],
    api_key: str,
) -> str:
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(record)},
        ],
    }
    response = post_json(endpoint, payload, api_key)
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError(f"OpenAI-compatible response missing choices: {response}")
    message = choices[0].get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError(
            f"OpenAI-compatible response missing message.content: {response}"
        )
    return extract_label(message["content"])


def classify_groq(
    endpoint: str,
    model: str,
    record: dict[str, object],
    api_key: str,
) -> str:
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(record)},
        ],
        "response_format": {"type": "json_object"},
    }
    response = post_json(endpoint, payload, api_key)
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        if "error" in response:
            raise ValueError(f"Groq API error: {response['error']}")
        raise ValueError(f"Groq response missing choices: {response}")
    message = choices[0].get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError(f"Groq response missing message.content: {response}")
    return extract_label(message["content"])


def find_npx() -> str:
    for name in ("npx.cmd", "npx.exe", "npx"):
        resolved = shutil.which(name)
        if resolved:
            return resolved
    raise ValueError("npx is not available on PATH")


def classify_opencode(
    model: str,
    record: dict[str, object],
) -> str:
    prompt = (
        SYSTEM_PROMPT
        + "\n\n"
        + user_prompt(record)
        + '\n\nReturn only {"label":"<one valid label>"}.'
    )
    command = [
        find_npx(),
        "opencode",
        "run",
        "--model",
        model,
        "--format",
        "json",
        "--archived",
        prompt,
    ]
    completed = subprocess.run(
        command,
        cwd=Path.cwd(),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise ValueError(f"OpenCode CLI failed ({completed.returncode}): {detail[:500]}")

    text_parts: list[str] = []
    for line in completed.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        part = event.get("part") if isinstance(event, dict) else None
        if isinstance(part, dict) and isinstance(part.get("text"), str):
            text_parts.append(part["text"])

    raw_content = "\n".join(text_parts).strip() or completed.stdout.strip()
    if not raw_content:
        raise ValueError("OpenCode CLI returned no text")
    return extract_label(raw_content)


def classify_nvidia(
    endpoint: str,
    model: str,
    record: dict[str, object],
    api_key: str,
) -> str:
    payload = {
        "model": model,
        "temperature": 0,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(record)},
        ],
        "response_format": {
            "type": "json_object",
        },
    }
    response = post_json(
        endpoint,
        payload,
        api_key,
        {"Accept": "application/json"},
    )
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        if "error" in response:
            raise ValueError(f"NVIDIA API error: {response['error']}")
        raise ValueError(f"NVIDIA response missing choices: {response}")
    message = choices[0].get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError(f"NVIDIA response missing message.content: {response}")
    return extract_label(message["content"])


def classify_gemini(
    endpoint: str,
    model: str,
    record: dict[str, object],
    api_key: str,
) -> str:
    payload = {
        "systemInstruction": {
            "parts": [{"text": SYSTEM_PROMPT}],
        },
        "contents": [
            {
                "role": "user",
                "parts": [{"text": user_prompt(record)}],
            }
        ],
        "generationConfig": {
            "temperature": 0,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "object",
                "properties": {
                    "label": {
                        "type": "string",
                        "enum": list(VALID_LABELS),
                    }
                },
                "required": ["label"],
            },
        },
    }
    url = endpoint
    if "{model}" in url:
        url = url.replace("{model}", model)
    elif not url.endswith(":generateContent"):
        url = f"{url.rstrip('/')}/models/{model}:generateContent"

    response = post_json(
        url,
        payload,
        None,
        {"x-goog-api-key": api_key},
    )
    candidates = response.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        if "error" in response:
            raise ValueError(f"Gemini API error: {response['error']}")
        raise ValueError(f"Gemini response missing candidates: {response}")
    content = candidates[0].get("content")
    if not isinstance(content, dict):
        raise ValueError(f"Gemini response missing content: {response}")
    parts = content.get("parts")
    if not isinstance(parts, list):
        raise ValueError(f"Gemini response missing content parts: {response}")
    text_parts = [
        part.get("text")
        for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    ]
    if not text_parts:
        raise ValueError(f"Gemini response missing text: {response}")
    return extract_label("\n".join(text_parts))


def classify_record(
    args: argparse.Namespace,
    record: dict[str, object],
) -> str:
    if not isinstance(record.get("text"), str):
        raise ValueError("input record 'text' must be a string")

    if args.provider == "ollama":
        return classify_ollama(args.endpoint, args.model, record)

    env_values = load_env_file(Path(".env"))
    if args.provider == "opencode":
        return classify_opencode(args.model, record)

    if args.provider == "groq":
        api_key = (
            args.api_key
            or os.environ.get("GROQ_API_KEY")
            or env_values.get("GROQ")
        )
        if not api_key:
            raise ValueError(
                "Groq provider requires --api-key, GROQ_API_KEY, or GROQ in .env"
            )
        return classify_groq(args.endpoint, args.model, record, api_key)

    if args.provider == "nvidia":
        api_key = (
            args.api_key
            or os.environ.get("NVIDIA_API_KEY")
            or env_values.get("API")
        )
        if not api_key:
            raise ValueError(
                "NVIDIA provider requires --api-key, NVIDIA_API_KEY, or API in .env"
            )
        return classify_nvidia(args.endpoint, args.model, record, api_key)

    if args.provider == "gemini":
        api_key = (
            args.api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or env_values.get("API")
        )
        if not api_key:
            raise ValueError(
                "Gemini provider requires --api-key, GEMINI_API_KEY, GOOGLE_API_KEY, or API in .env"
            )
        return classify_gemini(args.endpoint, args.model, record, api_key)

    api_key = (
        args.api_key
        or os.environ.get("OPENAI_API_KEY")
        or env_values.get("OPENAI_API_KEY")
    )
    if not api_key:
        raise ValueError(
            "OpenAI-compatible provider requires --api-key or OPENAI_API_KEY"
        )
    return classify_openai(args.endpoint, args.model, record, api_key)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify JSONL debate tags with an Ollama or OpenAI-compatible LLM."
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=Path("hspolicy26-tags.jsonl"),
        help="Unlabeled input JSONL.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("hspolicy26-tags-labeled.jsonl"),
        help="Append-only labeled checkpoint JSONL.",
    )
    parser.add_argument(
        "--provider",
        choices=("ollama", "openai", "gemini", "nvidia", "groq", "opencode"),
        default="ollama",
        help="LLM API format.",
    )
    parser.add_argument(
        "--endpoint",
        help="Chat endpoint URL. Ollama defaults to http://localhost:11434/api/chat.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name passed to the provider.",
    )
    parser.add_argument(
        "--api-key",
        help="Provider API key (or use the provider environment variable / .env).",
    )
    parser.add_argument(
        "--start-from",
        type=int,
        default=None,
        help="Zero-based input index. Default resumes after the existing output count.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of new classifications to write.",
    )
    parser.add_argument(
        "--retry-count",
        type=int,
        default=3,
        help="API retry attempts per tag.",
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        default=1.0,
        help="Seconds between retries.",
    )
    args = parser.parse_args(argv)
    if not args.model:
        parser.error("--model is required")
    if args.provider == "ollama":
        args.endpoint = args.endpoint or DEFAULT_OLLAMA_URL
    elif args.provider == "groq":
        args.endpoint = args.endpoint or DEFAULT_GROQ_URL
    elif args.provider == "nvidia":
        args.endpoint = args.endpoint or DEFAULT_NVIDIA_URL
    elif args.provider == "gemini":
        args.endpoint = args.endpoint or (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            "{model}:generateContent"
        )
    else:
        args.endpoint = args.endpoint or "https://api.openai.com/v1/chat/completions"
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.start_from is not None and args.start_from < 0:
        parser.error("--start-from must be at least 0")
    if args.retry_count < 1:
        parser.error("--retry-count must be at least 1")
    return args


def run(args: argparse.Namespace) -> int:
    existing_count = count_valid_output_lines(args.output)
    start_index = args.start_from if args.start_from is not None else existing_count
    if args.start_from is None:
        verify_output_prefix(args.input, args.output, existing_count)

    processed = 0
    for input_index, record in read_jsonl(args.input):
        if input_index < start_index:
            continue
        if args.limit is not None and processed >= args.limit:
            break

        label: str | None = None
        last_error: Exception | None = None
        for attempt in range(1, args.retry_count + 1):
            try:
                label = classify_record(args, record)
                break
            except (
                urllib.error.URLError,
                TimeoutError,
                json.JSONDecodeError,
                ValueError,
            ) as error:
                last_error = error
                if attempt < args.retry_count:
                    delay = args.retry_delay
                    if isinstance(error, urllib.error.HTTPError) and error.code == 429:
                        retry_after = error.headers.get("Retry-After")
                        if retry_after:
                            try:
                                delay = max(delay, float(retry_after))
                            except ValueError:
                                pass
                        delay = max(delay, 15 * attempt)
                    time.sleep(delay)

        if label is None:
            raise RuntimeError(
                f"failed to classify input index {input_index} after "
                f"{args.retry_count} attempts: {last_error}"
            )

        labeled = {
            "text": record["text"],
            "previous": record.get("previous"),
            "next": record.get("next"),
            "label": label,
        }
        with args.output.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(labeled, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

        processed += 1
        if processed == 1 or processed % 25 == 0:
            print(
                f"classified {processed} new tag(s); "
                f"input index {input_index}; label {label}",
                flush=True,
            )

    print(
        f"done: wrote {processed} new tag(s); "
        f"output has {count_valid_output_lines(args.output)} labeled tag(s)",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return run(parse_args(argv))
    except (
        FileNotFoundError,
        json.JSONDecodeError,
        OSError,
        ValueError,
        RuntimeError,
    ) as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    raise SystemExit(main())
