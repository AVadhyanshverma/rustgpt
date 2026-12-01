#!/usr/bin/env python3
"""Stream and mix datasets from data_i_think.txt into pretrain + SFT JSONL files."""

import argparse
import json
import os
import random
import re
from pathlib import Path
from typing import Iterator, Optional

from datasets import load_dataset


def clean_anthropic_md(md: str) -> str:
    lines = []
    for line in md.splitlines():
        s = line.strip()
        if s.startswith("[Skip to ") or s in ("Skip to main content", "Skip to footer"):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def format_intel_thread(row: dict) -> str:
    subj = (row.get("subject") or "").strip()
    raw_msgs = row.get("messages_json") or "[]"
    try:
        msgs = json.loads(raw_msgs) if isinstance(raw_msgs, str) else raw_msgs
    except Exception:
        return ""
    parts = [f"# {subj}"] if subj else []
    for m in msgs[:8]:
        body = re.sub(r"<[^>]+>", " ", str(m.get("body") or m.get("text") or ""))
        body = re.sub(r"\s+", " ", body).strip()
        if len(body) > 20:
            author = m.get("author") or "User"
            parts.append(f"{author}: {body}")
    return "\n\n".join(parts)


def iter_source(repo: str, max_bytes: int, sft_out: Optional[list], seed: int) -> Iterator[str]:
    written = 0
    try:
        if repo == "HuggingFaceTB/smollm-corpus":
            ds = load_dataset(repo, "fineweb-edu-dedup", split="train", streaming=True)
        else:
            ds = load_dataset(repo, split="train", streaming=True)
    except Exception as e:
        print(f"[WARN] Skipping {repo}: {e}")
        return

    rng = random.Random(seed)
    for row in ds:
        if written >= max_bytes:
            break
        text = ""
        if repo == "AdhyanshVerma/wiki-2008-2010":
            title = (row.get("title") or "").strip()
            body = (row.get("text") or "").strip()
            if len(body) > 100:
                text = f"# {title}\n\n{body}" if title else body
        elif repo == "AdhyanshVerma/pg-en":
            title = (row.get("title") or "").strip()
            body = (row.get("text") or "").strip()
            if len(body) > 400:
                # Take up to 16k chars per book segment to keep diversity high
                start = rng.randint(0, max(0, len(body) - 16000)) if len(body) > 16000 else 0
                chunk = body[start : start + 16000].strip()
                text = f"# {title}\n\n{chunk}" if title and title != "None" else chunk
        elif repo == "AdhyanshVerma/stack-2021-12-01":
            body = (row.get("text") or "").strip()
            if len(body) > 100:
                text = body[:12000]
            if sft_out is not None and len(sft_out) < 25000:
                q = (row.get("question_body_md") or "").strip()
                a = (row.get("best_answer") or "").strip()
                t = (row.get("title") or "").strip()
                if 20 < len(q) < 1500 and 20 < len(a) < 2000:
                    prompt = f"{t}\n\n{q}".strip() if t else q
                    sft_out.append({"prompt": prompt, "response": a})
        elif repo == "AdhyanshVerma/html-css-js-cot":
            q = (row.get("question_text") or "").strip()
            resp = (row.get("solution_full_response") or "").strip()
            code = (row.get("solution_code") or "").strip()
            if q and (resp or code):
                ans = resp if resp else code
                text = f"### Task:\n{q}\n\n### Solution:\n{ans[:8000]}"
                if sft_out is not None and len(ans) < 3500:
                    sft_out.append({"prompt": q[:1000], "response": ans})
        elif repo == "sphita/nvidia-blogs":
            title = (row.get("title") or "").strip()
            body = (row.get("clean_text") or "").strip()
            if len(body) > 150:
                text = f"# {title}\n\n{body}" if title else body
        elif repo == "sphita/openai-news":
            title = (row.get("title") or "").strip()
            body = (row.get("body_markdown") or row.get("body_text") or "").strip()
            if len(body) > 150:
                text = f"# {title}\n\n{body}" if title else body
        elif repo == "sphita/anthropic-crawl":
            title = (row.get("title") or "").strip()
            body = clean_anthropic_md(row.get("markdown") or "")
            if len(body) > 200:
                text = f"# {title}\n\n{body[:12000]}" if title else body[:12000]
        elif repo == "sphita/intel-community":
            text = format_intel_thread(row)
        elif repo == "HuggingFaceTB/smollm-corpus":
            body = (row.get("text") or "").strip()
            if len(body) > 150:
                text = body[:10000]

        if text:
            written += len(text.encode("utf-8"))
            yield text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("data/kaggle_mix_raw"))
    parser.add_argument("--total-mb", type=float, default=350.0)
    parser.add_argument("--include-fineweb-edu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    total_bytes = int(args.total_mb * 1024 * 1024)

    weights = [
        ("AdhyanshVerma/wiki-2008-2010", 0.25),
        ("AdhyanshVerma/stack-2021-12-01", 0.25),
        ("AdhyanshVerma/pg-en", 0.20),
        ("AdhyanshVerma/html-css-js-cot", 0.10),
        ("sphita/nvidia-blogs", 0.05),
        ("sphita/openai-news", 0.05),
        ("sphita/anthropic-crawl", 0.05),
        ("sphita/intel-community", 0.05),
    ]
    if args.include_fineweb_edu:
        weights = [(r, w * 0.85) for r, w in weights] + [
            ("HuggingFaceTB/smollm-corpus", 0.15)
        ]

    docs = []
    sft_pairs = []
    for repo, frac in weights:
        budget = int(total_bytes * frac)
        print(f"Streaming {repo} (target {budget / (1024 * 1024):.1f} MB)...")
        count = 0
        for doc in iter_source(repo, budget, sft_pairs, args.seed):
            docs.append(doc)
            count += 1
        print(f"  collected {count} docs")

    rng = random.Random(args.seed)
    rng.shuffle(docs)
    rng.shuffle(sft_pairs)

    pretrain_path = args.out_dir / "corpus_mix.jsonl"
    with pretrain_path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")

    sft_path = args.out_dir / "sft_mix.jsonl"
    with sft_path.open("w", encoding="utf-8") as f:
        for pair in sft_pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    pretrain_mb = os.path.getsize(pretrain_path) / (1024 * 1024)
    print(f"Wrote {len(docs)} pretrain docs ({pretrain_mb:.1f} MB) -> {pretrain_path}")
    print(f"Wrote {len(sft_pairs)} SFT prompt/response pairs -> {sft_path}")


if __name__ == "__main__":
    main()
