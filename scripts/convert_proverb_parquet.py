#!/usr/bin/env python3
"""Convert Yoruba proverb HF parquet to JSONL, TSV, and YoMark-ready references."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_data import normalize_yoruba_text

TRANSLATE_PREFIX = "Translate the following Yoruba proverb to English:"
EXPLAIN_PREFIX = "Explain the meaning and message of the Yoruba proverb:"
GENERATE_PREFIX = "Generate a Yoruba proverb based on the following keywords:"

PROVERB_IN_QUOTES_RE = re.compile(r"'([^']+)'")
ROWS_PER_GROUP = 6

INSTRUCTION_PREFIXES = (
    TRANSLATE_PREFIX,
    EXPLAIN_PREFIX,
    GENERATE_PREFIX,
)


def classify_task(inp: str) -> str:
    if inp.startswith(TRANSLATE_PREFIX):
        return "translate_yo_to_en"
    if inp.startswith(EXPLAIN_PREFIX):
        return "explain_proverb"
    if inp.startswith(GENERATE_PREFIX):
        return "generate_from_keywords"
    if inp.startswith("Insightful, Perceptive"):
        return "keywords_to_proverb"
    if not inp.startswith(("Translate", "Explain", "Generate")):
        return "proverb_pair"
    return "other"


def extract_quoted_proverb(text: str) -> str | None:
    match = PROVERB_IN_QUOTES_RE.search(text)
    return match.group(1) if match else None


def extract_yoruba_after_prefix(text: str, prefix: str) -> str | None:
    """Pull Yoruba proverb from instruction row; strip English wrapper only."""
    if not text.startswith(prefix):
        return None
    rest = text[len(prefix) :].strip()
    if rest.startswith("'") and rest.endswith("'") and len(rest) >= 2:
        return rest[1:-1]
    return extract_quoted_proverb(rest)


def is_instruction_input(inp: str) -> bool:
    return inp.startswith(INSTRUCTION_PREFIXES)


_YORUBA_MARKERS = set("ẹọṣẸỌṢàáèéìíòóùúẹ̀ẹ́ọ̀ọ́ńṢ")
_KEYWORD_LIST_RE = re.compile(
    r"^[A-Za-z][A-Za-z\s,]+:\s*$|^(?:Insightful|Wary|Clever|Bold|Brave|Happy|Wise),"
)


def looks_like_yoruba(text: str) -> bool:
    """Reject English keyword prompts mis-tagged as proverb text."""
    text = text.strip()
    if not text or is_instruction_input(text):
        return False
    if _KEYWORD_LIST_RE.match(text):
        return False
    if any(c in text for c in _YORUBA_MARKERS):
        return True
    if any(ord(c) in range(0x0300, 0x036F) for c in text):
        return True
    if "," in text:
        parts = [p.strip() for p in text.split(",") if p.strip()]
        if len(parts) >= 4 and all(p[:1].isupper() for p in parts if p[:1].isalpha()):
            return False
    return False


def build_owe_rows(flat_rows: list[dict]) -> list[dict]:
    """
    One unique row per Yoruba proverb: translate_yo_to_en only (group 0).

    Avoids duplicate translate/explain/proverb_pair rows and English keyword
    lists that were misclassified as Yoruba.
    """
    by_group: dict[int, dict] = {}
    for row in flat_rows:
        gid = row["group_id"]
        by_group.setdefault(gid, {})[row["task"]] = row

    candidates: list[tuple[int, str, str]] = []
    skipped = 0
    for gid in sorted(by_group):
        translate = by_group[gid].get("translate_yo_to_en")
        if not translate:
            skipped += 1
            continue
        yor_text = translate["yoruba_text_norm"]
        yor_translation = translate["english_text"].strip()
        if not yor_text or not yor_translation or not looks_like_yoruba(yor_text):
            skipped += 1
            continue
        candidates.append((gid, yor_text, yor_translation))

    # Unique by yor_text; keep earliest group_id on collision
    unique: dict[str, tuple[int, str]] = {}
    for gid, yor_text, yor_translation in candidates:
        if yor_text not in unique:
            unique[yor_text] = (gid, yor_translation)

    owe = [
        {
            "id": f"owe_{i:05d}",
            "yor_text": yor_text,
            "yor_translation": unique[yor_text][1],
        }
        for i, yor_text in enumerate(
            sorted(unique.keys(), key=lambda y: unique[y][0])
        )
    ]
    return owe


def strip_wrapping_quotes(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        return text[1:-1]
    return text


def yoruba_side(task: str, inp: str, out: str) -> str | None:
    if task in {"translate_yo_to_en", "explain_proverb"}:
        return extract_quoted_proverb(inp)
    if task == "generate_from_keywords":
        return strip_wrapping_quotes(out)
    if task == "proverb_pair":
        return inp.strip()
    if task == "keywords_to_proverb":
        return strip_wrapping_quotes(out)
    return None


def english_side(task: str, inp: str, out: str) -> str | None:
    if task in {"translate_yo_to_en", "explain_proverb", "proverb_pair"}:
        return out.strip()
    return None


def row_record(group_id: int, row_idx: int, inp: str, out: str) -> dict:
    task = classify_task(inp)
    yo = yoruba_side(task, inp, out)
    en = english_side(task, inp, out)
    yo_norm = normalize_yoruba_text(yo) if yo else ""
    return {
        "id": f"group_{group_id:05d}_row_{row_idx}",
        "group_id": group_id,
        "row_idx": row_idx,
        "task": task,
        "input": inp,
        "output": out,
        "yoruba_text": yo or "",
        "yoruba_text_norm": yo_norm,
        "english_text": en or "",
    }


def group_record(group_id: int, rows: list[dict]) -> dict:
    by_task = {r["task"]: r for r in rows}
    ref = ""
    for key in ("translate_yo_to_en", "explain_proverb", "proverb_pair"):
        if key in by_task and by_task[key]["yoruba_text_norm"]:
            ref = by_task[key]["yoruba_text_norm"]
            break
    if not ref:
        for r in rows:
            if r["yoruba_text_norm"]:
                ref = r["yoruba_text_norm"]
                break

    return {
        "group_id": group_id,
        "proverb_yoruba_norm": ref,
        "translate_en": by_task.get("translate_yo_to_en", {}).get("english_text", ""),
        "explain_en": by_task.get("explain_proverb", {}).get("english_text", ""),
        "generate_yoruba": by_task.get("generate_from_keywords", {}).get("yoruba_text_norm", ""),
        "keywords_yoruba": by_task.get("keywords_to_proverb", {}).get("yoruba_text_norm", ""),
        "rows": [r["id"] for r in rows],
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_tsv(path: Path, records: list[dict], columns: list[str]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    p = argparse.ArgumentParser(description="Convert proverb parquet to JSONL/TSV")
    p.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "train-00000-of-00001.parquet",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "proverbs",
    )
    args = p.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"Missing {args.input}")

    df = pd.read_parquet(args.input)
    if list(df.columns) != ["input", "output"]:
        raise SystemExit(f"Unexpected columns: {list(df.columns)}")

    n = len(df)
    if n % ROWS_PER_GROUP != 0:
        raise SystemExit(f"Row count {n} is not a multiple of {ROWS_PER_GROUP}")

    flat_rows: list[dict] = []
    groups: list[dict] = []
    num_groups = n // ROWS_PER_GROUP

    for gid in range(num_groups):
        chunk = df.iloc[gid * ROWS_PER_GROUP : (gid + 1) * ROWS_PER_GROUP]
        group_rows = []
        for row_idx, (_, row) in enumerate(chunk.iterrows()):
            rec = row_record(gid, row_idx, row["input"], row["output"])
            flat_rows.append(rec)
            group_rows.append(rec)
        groups.append(group_record(gid, group_rows))

    out = args.out_dir
    write_jsonl(out / "train.jsonl", flat_rows)
    write_jsonl(out / "groups.jsonl", groups)

    flat_cols = [
        "id",
        "group_id",
        "row_idx",
        "task",
        "input",
        "output",
        "yoruba_text",
        "yoruba_text_norm",
        "english_text",
    ]
    write_tsv(out / "train.tsv", flat_rows, flat_cols)

    group_cols = [
        "group_id",
        "proverb_yoruba_norm",
        "translate_en",
        "explain_en",
        "generate_yoruba",
        "keywords_yoruba",
    ]
    write_tsv(out / "groups.tsv", groups, group_cols)

    # YoMark reference: one gold Yoruba line per proverb group
    yomark_refs = [
        {
            "group_id": g["group_id"],
            "reference_yoruba": g["proverb_yoruba_norm"],
            "translate_en": g["translate_en"],
            "explain_en": g["explain_en"],
        }
        for g in groups
        if g["proverb_yoruba_norm"]
    ]
    write_tsv(
        out / "yomark_reference.tsv",
        yomark_refs,
        ["group_id", "reference_yoruba", "translate_en", "explain_en"],
    )

    owe_rows = build_owe_rows(flat_rows)
    write_tsv(
        out / "owe_train.tsv",
        owe_rows,
        ["id", "yor_text", "yor_translation"],
    )
    # Convenience copy at repo root
    write_tsv(
        args.out_dir.parent.parent / "owe_train.tsv",
        owe_rows,
        ["id", "yor_text", "yor_translation"],
    )

    task_counts: dict[str, int] = {}
    for r in flat_rows:
        task_counts[r["task"]] = task_counts.get(r["task"], 0) + 1

    print(f"Read {n} rows from {args.input}")
    print(f"Groups: {num_groups}")
    print("Tasks:", task_counts)
    print(f"YoMark references: {len(yomark_refs)}")
    print(f"Owe train pairs: {len(owe_rows)}")
    print(f"Wrote {out}/")
    print("  owe_train.tsv  (id, yor_text, yor_translation)")
    print("  train.jsonl, train.tsv")
    print("  groups.jsonl, groups.tsv")
    print("  yomark_reference.tsv")
    print(f"Wrote {args.out_dir.parent.parent / 'owe_train.tsv'}")


if __name__ == "__main__":
    main()
