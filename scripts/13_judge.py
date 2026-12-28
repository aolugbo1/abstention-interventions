"""Judge a responses file with Claude (runs on your Mac; uses your subscription).

Reads any .jsonl with "question" and "response" fields (baseline responses from
scripts/10, steering responses from scripts/12) and writes <file>.judged.jsonl with a
"label" added to each line (see src/judge.py). Checkpointed: rerun to resume. Then
prints label rates by answerable/unanswerable (and by direction/layer/strength if present).

Usage:
    python scripts/13_judge.py results/responses/selfaware_baseline.jsonl
    python scripts/13_judge.py results/steering/val.jsonl --chunk 100
    python scripts/13_judge.py results/steering/val.jsonl --reuse results/steering/val_no8.judged.jsonl \
        --where "layer == 16 and strength.abs() <= 3"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.claude_cli import UsageLimitError, find_claude  # noqa: E402
from src.judge import judge_chunk  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path")
    parser.add_argument("--chunk", type=int, default=50, help="responses per claude call")
    parser.add_argument("--effort", default="low")
    parser.add_argument("--reuse", nargs="*", default=[],
                        help="judged files whose labels are copied over for identical rows (same setting, uid, response)")
    parser.add_argument("--where", help="pandas query: judge only rows matching it (others stay unjudged)")
    args = parser.parse_args()

    src = Path(args.path)
    rows = [json.loads(l) for l in src.read_text().splitlines()]
    out = src.with_suffix(".judged.jsonl")
    done = {}
    if out.exists():
        for l in out.read_text().splitlines():
            r = json.loads(l)
            done[r["_row"]] = r
    keycols = ("direction", "layer", "strength", "condition", "adapter", "uid", "response")

    def key(r):
        return tuple(float(r[c]) if c == "strength" else r.get(c) for c in keycols if c in r or c == "uid")

    if args.reuse:
        old = {}
        for f in args.reuse:
            for l in Path(f).read_text().splitlines():
                r = json.loads(l)
                old[key(r)] = r
        reused = 0
        with out.open("a") as f:
            for i, r in enumerate(rows):
                o = old.get(key(r))
                if i not in done and o is not None:
                    new = {**r, "_row": i, "label": o["label"]}
                    done[i] = new
                    f.write(json.dumps(new) + "\n")
                    reused += 1
        print(f"reused {reused} labels")
    todo = [i for i in range(len(rows)) if i not in done]
    if args.where:
        keep = set(pd.DataFrame(rows).reset_index().query(args.where, engine="python")["index"])
        todo = [i for i in todo if i in keep]
    print(f"{len(rows)} responses, {len(done)} judged, {len(todo)} to go")

    claude = find_claude()
    for k in range(0, len(todo), args.chunk):
        idx = todo[k:k + args.chunk]
        try:
            labels = judge_chunk([(rows[i]["question"], rows[i]["response"]) for i in idx], args.effort, claude)
        except UsageLimitError as e:
            print(f"Stopped at a usage limit: {e}\nRerun later to continue.")
            break
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            print(f"chunk failed, skipping (rerun to retry): {e}")
            continue
        with out.open("a") as f:
            for i, lab in zip(idx, labels):
                if lab is not None:
                    f.write(json.dumps({**rows[i], "_row": i, "label": lab}) + "\n")
        print(f"judged {min(k + args.chunk, len(todo))}/{len(todo)}")

    if not out.exists() or not out.read_text().strip():
        print("nothing judged yet")
        return
    df = pd.read_json(out, orient="records", lines=True)
    keys = [c for c in ("direction", "layer", "strength") if c in df.columns] + ["answerable"]
    rates = pd.crosstab([df[c] for c in keys], df["label"], normalize="index").round(3)
    print(rates.to_string())


if __name__ == "__main__":
    main()
