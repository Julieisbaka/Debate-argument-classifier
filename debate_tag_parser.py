#!/usr/bin/env python3
"""Extract debate tags from DOCX files while preserving argument boundaries."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from docx import Document
from docx.document import Document as DocumentType
from docx.table import Table
from docx.text.paragraph import Paragraph


DEFAULT_BOUNDARY_MARKERS = ("START_OF_BLOCK", "END_OF_BLOCK")
DEFAULT_HEADING_PATTERN = r"^Heading\s+[1-3]$"
DEFAULT_TAG_STYLES = ("Tag", "Heading 4", "Analytic", "Undertag")


@dataclass(frozen=True)
class SourceParagraph:
    text: str
    style: str
    fully_bold: bool
    position: int


@dataclass(frozen=True)
class Tag:
    text: str
    position: int
    style: str


@dataclass
class Block:
    title: str | None
    tags: list[Tag]


def normalize_text(text: str) -> str:
    """Collapse Word line breaks and repeated whitespace."""
    return " ".join(text.replace("\u00a0", " ").split())


def iter_document_paragraphs(document: DocumentType) -> Iterator[Paragraph]:
    """Yield paragraphs from the main document body, including tables."""
    from docx.oxml.text.paragraph import CT_P
    from docx.oxml.table import CT_Tbl

    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            table = Table(child, document)
            for row in table.rows:
                seen_cells: set[int] = set()
                for cell in row.cells:
                    cell_id = id(cell._tc)
                    if cell_id in seen_cells:
                        continue
                    seen_cells.add(cell_id)
                    for paragraph in cell.paragraphs:
                        yield paragraph
                    for nested_table in cell.tables:
                        for nested_row in nested_table.rows:
                            for nested_cell in nested_row.cells:
                                for paragraph in nested_cell.paragraphs:
                                    yield paragraph


def paragraph_style(paragraph: Paragraph) -> str:
    return paragraph.style.name if paragraph.style is not None else ""


def is_fully_bold(paragraph: Paragraph) -> bool:
    runs = [run for run in paragraph.runs if normalize_text(run.text)]
    if not runs:
        return False
    return all(run.bold is True for run in runs)


def read_paragraphs(path: Path) -> list[SourceParagraph]:
    document = Document(str(path))
    paragraphs: list[SourceParagraph] = []
    for position, paragraph in enumerate(iter_document_paragraphs(document)):
        text = normalize_text(paragraph.text)
        if text:
            paragraphs.append(
                SourceParagraph(
                    text=text,
                    style=paragraph_style(paragraph),
                    fully_bold=is_fully_bold(paragraph),
                    position=position,
                )
            )
    return paragraphs


def marker_kind(text: str, markers: tuple[str, str]) -> str | None:
    stripped = text.strip()
    start, end = markers
    if stripped.casefold() == start.casefold():
        return "start"
    if stripped.casefold() == end.casefold():
        return "end"
    return None


def parse_blocks(
    paragraphs: Sequence[SourceParagraph],
    *,
    tag_styles: Sequence[str],
    heading_pattern: str,
    tag_pattern: str | None,
    markers: tuple[str, str],
) -> list[Block]:
    heading_re = re.compile(heading_pattern, re.IGNORECASE)
    tag_re = re.compile(tag_pattern, re.IGNORECASE) if tag_pattern else None
    normalized_tag_styles = {style.strip().casefold() for style in tag_styles if style.strip()}
    blocks: list[Block] = []
    block: Block | None = None

    def ensure_block(title: str | None = None) -> Block:
        nonlocal block
        if block is None:
            block = Block(title=title, tags=[])
        return block

    def finish_block() -> None:
        nonlocal block
        if block is not None and (block.title is not None or block.tags):
            blocks.append(block)
        block = None

    for paragraph in paragraphs:
        marker = marker_kind(paragraph.text, markers)
        if marker == "start":
            finish_block()
            continue
        if marker == "end":
            finish_block()
            continue

        if heading_re.search(paragraph.style):
            finish_block()
            block = Block(title=paragraph.text, tags=[])
            continue

        is_tag = (
            paragraph.style.casefold() in normalized_tag_styles
            or paragraph.fully_bold
            or (tag_re is not None and tag_re.search(paragraph.text) is not None)
        )
        if is_tag and any(character.isalnum() for character in paragraph.text):
            ensure_block().tags.append(
                Tag(
                    text=paragraph.text,
                    position=paragraph.position,
                    style=paragraph.style,
                )
            )

    finish_block()
    return blocks


def records_for_document(path: Path, blocks: Sequence[Block]) -> Iterator[dict[str, object]]:
    for block_index, block in enumerate(blocks, start=1):
        for tag_index, tag in enumerate(block.tags):
            yield {
                "source": str(path),
                "block_id": f"{path.stem}:{block_index}",
                "block_index": block_index,
                "block_title": block.title,
                "tag_index": tag_index,
                "paragraph_index": tag.position,
                "tag_style": tag.style,
                "text": tag.text,
                "previous": block.tags[tag_index - 1].text if tag_index > 0 else None,
                "next": (
                    block.tags[tag_index + 1].text
                    if tag_index + 1 < len(block.tags)
                    else None
                ),
                "start_of_block": tag_index == 0,
                "end_of_block": tag_index == len(block.tags) - 1,
                "label": None,
            }


def discover_inputs(inputs: Iterable[Path], recursive: bool) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        if item.is_file():
            if item.suffix.casefold() != ".docx":
                raise ValueError(f"Input file is not a DOCX document: {item}")
            files.append(item)
        elif item.is_dir():
            files.extend(item.rglob("*.docx") if recursive else item.glob("*.docx"))
        else:
            raise FileNotFoundError(f"Input does not exist: {item}")
    return sorted(set(files), key=lambda path: str(path).casefold())


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract debate tags from DOCX files into JSONL context blocks."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="DOCX files or directories containing DOCX files.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("tags.jsonl"),
        help="Output JSONL path (default: tags.jsonl).",
    )
    parser.add_argument(
        "--tag-style",
        action="append",
        dest="tag_styles",
        metavar="STYLE",
        help=(
            "Word paragraph style considered a tag. Repeat this option to add "
            f"styles; defaults: {', '.join(DEFAULT_TAG_STYLES)}."
        ),
    )
    parser.add_argument(
        "--heading-pattern",
        default=DEFAULT_HEADING_PATTERN,
        help="Regex matched against style names to identify argument boundaries.",
    )
    parser.add_argument(
        "--tag-pattern",
        help="Optional regex matched against paragraph text to identify tags.",
    )
    parser.add_argument(
        "--start-marker",
        default=DEFAULT_BOUNDARY_MARKERS[0],
        help="Paragraph text that starts a new block.",
    )
    parser.add_argument(
        "--end-marker",
        default=DEFAULT_BOUNDARY_MARKERS[1],
        help="Paragraph text that ends the current block.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search input directories for DOCX files.",
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> int:
    files = discover_inputs(args.inputs, args.recursive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    record_count = 0
    block_count = 0

    with args.output.open("w", encoding="utf-8", newline="\n") as output:
        for path in files:
            blocks = parse_blocks(
                read_paragraphs(path),
                tag_styles=(*DEFAULT_TAG_STYLES, *(args.tag_styles or ())),
                heading_pattern=args.heading_pattern,
                tag_pattern=args.tag_pattern,
                markers=(args.start_marker, args.end_marker),
            )
            records = list(records_for_document(path, blocks))
            if not records:
                print(f"warning: no candidate tags found in {path}", file=sys.stderr)
            block_count += sum(bool(block.tags) for block in blocks)
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                record_count += 1

    print(
        f"Extracted {record_count} tags from {len(files)} document(s) "
        f"across {block_count} block(s) into {args.output}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return run(parse_args(argv))
    except (FileNotFoundError, ValueError, OSError) as error:
        raise SystemExit(f"error: {error}") from error


if __name__ == "__main__":
    raise SystemExit(main())
