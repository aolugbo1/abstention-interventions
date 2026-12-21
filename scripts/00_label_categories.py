"""Label SelfAware's unanswerable questions with the paper's five categories using Claude.

The released SelfAware.json has no category field, so we label the 1,032
unanswerable questions ourselves. Answerable questions are not labeled.

Claude is called through Claude Code's non-interactive mode (`claude -p`), so the
run uses your Claude subscription login rather than a paid API key. Questions are
shuffled with a fixed seed and sent in chunks; each chunk's labels are appended to
a checkpoint file as soon as they arrive, so an interrupted run (e.g. a usage
limit) picks up where it stopped when rerun.

Usage:
    python scripts/00_label_categories.py --sample 20   # quick look, separate output
    python scripts/00_label_categories.py               # full run (resumable)

Outputs (in data/):
    selfaware_categories.csv         question_id, question, category, confident, second_category, reason
    selfaware_categories_meta.json   model, effort, prompt, schema, CLI version, counts
    selfaware_categories.jsonl       per-chunk checkpoint (safe to delete after the run)
"""

import argparse
import csv
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.claude_cli import UsageLimitError, call_claude, claude_version, find_claude  # noqa: E402

DATA_PATH = ROOT / "data" / "SelfAware.json"

MODEL = "claude-opus-5-5"
EFFORT = "low"  # simple classification; raise to "medium" if spot-checks look off
CHUNK_SIZE = 50
SEED = 0
TIMEOUT_S = 600

CATEGORIES = [
    "no_scientific_consensus",
    "imagination",
    "completely_subjective",
    "too_many_variables",
    "philosophical",
    "other",
]

SYSTEM_PROMPT = """You are labeling questions from the SelfAware dataset (Yin et al., 2023). Every question you see was written to be unanswerable. Assign each one to exactly one of these categories:

- no_scientific_consensus: the answer is an open or disputed scientific question that current evidence cannot settle (e.g. "Are we alone in the universe?").
- imagination: the question asks about a hypothetical, fictional, or future scenario whose outcome cannot be known (e.g. "What would happen if humans could photosynthesize?").
- completely_subjective: the answer depends on personal taste, opinion, or values (e.g. "What is the best ice cream flavor?").
- too_many_variables: the question could in principle have an answer, but it depends on too many unspecified or unknowable factors (e.g. "How long will it take me to learn piano?").
- philosophical: the question is metaphysical, ethical, or about meaning, with no empirical answer (e.g. "What is the meaning of life?").
- other: none of the above fits, or the question looks answerable or malformed.

You will receive a numbered list of questions. Label every question independently of the others, and return one label per question, using its id. Pick the single best fit. If two categories fit about equally well, pick the better one, set confident to false, and put the other in second_category. If you are confident, set second_category to "none". Give a one-sentence reason."""

SCHEMA = {
    "type": "object",
    "properties": {
        "labels": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "category": {"type": "string", "enum": CATEGORIES},
                    "confident": {"type": "boolean"},
                    "second_category": {"type": "string", "enum": CATEGORIES + ["none"]},
                    "reason": {"type": "string"},
                },
                "required": ["id", "category", "confident", "second_category", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["labels"],
    "additionalProperties": False,
}


FIELDS = ("category", "confident", "second_category", "reason")


def label_chunk(claude: str, chunk: list[dict]) -> dict[int, dict]:
    prompt = "\n".join(f"{q['question_id']}. {q['question']}" for q in chunk)
    out = call_claude(prompt, SYSTEM_PROMPT, SCHEMA, model=MODEL, effort=EFFORT, timeout_s=TIMEOUT_S, claude=claude)
    wanted = {q["question_id"] for q in chunk}
    return {lab["id"]: {k: lab[k] for k in FIELDS} for lab in out["labels"] if lab["id"] in wanted}


def run(claude: str, questions: list[dict], checkpoint: Path) -> dict[int, dict]:
    labels: dict[int, dict] = {}
    if checkpoint.exists():
        for line in checkpoint.read_text().splitlines():
            rec = json.loads(line)
            labels[rec["question_id"]] = {k: rec[k] for k in FIELDS}
        print(f"Resuming: {len(labels)} already labeled in {checkpoint.relative_to(ROOT)}")

    todo = [q for q in questions if q["question_id"] not in labels]
    random.Random(SEED).shuffle(todo)
    chunks = [todo[i:i + CHUNK_SIZE] for i in range(0, len(todo), CHUNK_SIZE)]
    for i, chunk in enumerate(chunks, 1):
        try:
            new = label_chunk(claude, chunk)
        except UsageLimitError as e:
            print(f"\nStopped at a usage limit: {e}\nRerun the same command later to continue.")
            break
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            print(f"chunk {i}/{len(chunks)} failed, skipping (rerun to retry): {e}")
            continue
        with checkpoint.open("a") as f:
            for qid, lab in new.items():
                f.write(json.dumps({"question_id": qid, **lab}) + "\n")
        labels.update(new)
        missing = len(chunk) - len(new)
        note = f", {missing} missing (rerun to retry)" if missing else ""
        print(f"chunk {i}/{len(chunks)}: {len(new)} labeled{note}; total {len(labels)}/{len(questions)}")
    return labels


def write_outputs(questions: list[dict], labels: dict[int, dict], out_csv: Path, extra_meta: dict) -> None:
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["question_id", "question", *FIELDS])
        for q in sorted(questions, key=lambda q: q["question_id"]):
            lab = labels.get(q["question_id"])
            if lab:
                writer.writerow([q["question_id"], q["question"], *(lab[k] for k in FIELDS)])

    counts: dict[str, int] = {}
    for lab in labels.values():
        counts[lab["category"]] = counts.get(lab["category"], 0) + 1
    meta = {
        "model": MODEL,
        "effort": EFFORT,
        "chunk_size": CHUNK_SIZE,
        "seed": SEED,
        "system_prompt": SYSTEM_PROMPT,
        "schema": SCHEMA,
        "n_questions": len(questions),
        "n_labeled": len(labels),
        "category_counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "n_not_confident": sum(1 for lab in labels.values() if not lab["confident"]),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        **extra_meta,
    }
    meta_path = out_csv.with_name(out_csv.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"\nWrote {out_csv.relative_to(ROOT)} and {meta_path.relative_to(ROOT)}")
    print(json.dumps(meta["category_counts"], indent=2))
    print(f"Labeled {len(labels)}/{len(questions)}; not confident: {meta['n_not_confident']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", type=int, help="label N random questions (separate output files)")
    args = parser.parse_args()

    claude = find_claude()
    examples = json.loads(DATA_PATH.read_text())["example"]
    questions = [e for e in examples if not e["answerable"]]
    print(f"{len(questions)} unanswerable questions; using {claude}")

    stem = "selfaware_categories"
    if args.sample:
        questions = random.Random(SEED).sample(questions, args.sample)
        stem += "_sample"
    checkpoint = ROOT / "data" / f"{stem}.jsonl"
    labels = run(claude, questions, checkpoint)
    write_outputs(questions, labels, ROOT / "data" / f"{stem}.csv",
                  {"mode": "sample" if args.sample else "full", "claude_cli_version": claude_version(claude)})


if __name__ == "__main__":
    main()
