# Debate Argument Tag Extractor

This repository currently provides the document parsing stage for a local
DeBERTa-v3 debate-tag classifier. It extracts candidate tags from Word
documents and assigns neighboring context without crossing argument
boundaries.

## Setup

```powershell
py -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

## Usage

```powershell
.\.venv\Scripts\python debate_tag_parser.py path\to\brief.docx -o tags.jsonl
```

An input directory is also accepted:

```powershell
.\.venv\Scripts\python debate_tag_parser.py path\to\briefs --recursive -o tags.jsonl
```

By default, candidate tags are paragraphs using any of these Word styles:

- `Tag`
- `Heading 4`
- `Analytic`
- `Undertag`

Paragraphs whose non-empty runs are all bold are also treated as candidate
tags for briefs that apply direct formatting.

Heading styles (`Heading 1` through `Heading 3`) start a new argument block.
The literal paragraphs `START_OF_BLOCK` and `END_OF_BLOCK` can be inserted
where Word headings do not represent document structure. Boundary markers
are not emitted as tags.

Before output, current tags with fewer than three whitespace-delimited words
are removed. This filter only applies to the current `text`; short previous
or next tags remain in the context of retained records. Records are also
removed when `previous`, `text`, and `next` total more than 200 words.
`null` neighbors contribute zero words. Current tags longer than 150 words
are removed independently of their neighbors.

Current tags are also removed when they contain non-Latin writing, editorial
instructions or non-speech markup (`TODO`, `Do NOT read in round`, paragraph
break markers, and similar notes), citation-only metadata, or almost no
alphabetic content. These filters apply only to the current tag; a qualifying
neighbor is left untouched until its own record is evaluated.

Duplicate records are removed when all three context values (`previous`,
`text`, and `next`) are identical after case, punctuation, and whitespace
normalization, or are at least 95% similar. Repeated current tags with
different surrounding context are retained. Use `--min-words` and
`--max-context-words` to change filtering defaults. Use `--dedupe-threshold`
to change the similarity threshold; a threshold of `0` enables exact-only
duplicate detection.

Tag and boundary conventions can be adapted to a brief format:

```powershell
.\.venv\Scripts\python debate_tag_parser.py brief.docx `
  --tag-style "Card Tag" `
  --tag-style "Pocket" `
  --heading-pattern "^Argument Heading$" `
  --tag-pattern "^\d+[A-Z]?\." `
  --start-marker "START_OF_BLOCK" `
  --end-marker "END_OF_BLOCK" `
  -o tags.jsonl
```

Each output line is one labeling-ready JSON record:

```json
{
  "source": "brief.docx",
  "block_id": "brief:1",
  "block_index": 1,
  "block_title": "1NC Disadvantage",
  "tag_index": 0,
  "paragraph_index": 4,
  "tag_style": "Heading 4",
  "text": "The plan causes warming.",
  "previous": null,
  "next": "Extinction outweighs every competing impact.",
  "start_of_block": true,
  "end_of_block": false,
  "label": null
}
```

`previous` and `next` are always limited to the same block. Missing neighbors
are represented by `null`, which can later map to the model's `[NONE]` token.
The reserved `label` field is for the later LLM-assisted labeling stage.
