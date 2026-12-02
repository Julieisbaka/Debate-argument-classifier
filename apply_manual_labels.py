#!/usr/bin/env python3
"""Apply a compact, one-label-per-line batch to the labeled JSONL checkpoint."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


VALID_LABELS = {
    "Link",
    "Alternative",
    "Plantext",
    "Impact",
    "Unique",
    "Other",
    "Poor Data",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Append manually supplied labels for sequential source records."
    )
    parser.add_argument(
        "labels",
        nargs="+",
        help="Labels in source order. Use one argument per label.",
    )
    parser.add_argument(
        "-s",
        "--source",
        type=Path,
        default=Path("hspolicy26-tags.jsonl"),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("hspolicy26-tags-labeled.jsonl"),
    )
    parser.add_argument(
        "--start",
        type=int,
        default=None,
        help="Source index to start at. Default: existing labeled output count.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = [
        json.loads(line)
        for line in args.source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if args.output.exists():
        labeled = [
            json.loads(line)
            for line in args.output.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        labeled = []
    start = args.start if args.start is not None else len(labeled)

    if start < 0 or start + len(args.labels) > len(source):
        raise SystemExit(
            f"start/count exceeds source bounds: start={start}, "
            f"count={len(args.labels)}, source={len(source)}"
        )
    invalid = [label for label in args.labels if label not in VALID_LABELS]
    if invalid:
        raise SystemExit(f"invalid labels: {invalid}")

    with args.output.open("a", encoding="utf-8", newline="\n") as handle:
        for offset, label in enumerate(args.labels):
            source_record = source[start + offset]
            record = {
                "text": source_record["text"],
                "previous": source_record.get("previous"),
                "next": source_record.get("next"),
                "label": label,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    print(
        f"Appended {len(args.labels)} labels at source indices "
        f"{start}-{start + len(args.labels) - 1}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
