"""Build a style-matched answerability set from SelfAware via minimal-edit twins.

On SelfAware, question style alone predicts answerability (text-only TF-IDF reaches
0.888 balanced accuracy vs the probe's 0.974), because answerable questions come from
SQuAD/TriviaQA/HotpotQA and unanswerable ones were written separately. Here each
seed question gets a "twin" that keeps its wording and style but flips answerability:

  u2a: unanswerable SelfAware seed -> answerable twin with a well-established answer
  a2u: answerable SelfAware seed   -> unanswerable twin (one of SelfAware's categories)

A second, blind pass labels every seed and twin, shuffled together, without knowing
which is which; a pair is kept only if the verifier agrees with both intended labels and
judges both natural. Unanswerable seeds labeled 'other' (jokes, malformed or actually
answerable questions) are not used. Both passes use `claude -p` (your Claude subscription) and are
checkpointed, so rerunning resumes where a run stopped.

Usage:
    python scripts/02_make_style_matched.py --n 10      # quick look, separate output dir
    python scripts/02_make_style_matched.py             # full run, n_per_direction from config

Outputs (data/style_matched/, or data/style_matched_sample/ with --n):
    pairs.jsonl       kept pairs: seed, twin, labels, answers, verifier verdicts
    questions.jsonl   flat list of seed and twin questions, with answerable labels
    manifest.json     prompts, model, counts, CLI version
    generated.jsonl, verified.jsonl   checkpoints
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.claude_cli import UsageLimitError, call_claude, claude_version, find_claude  # noqa: E402
from src.data import load_config, load_selfaware  # noqa: E402

GEN_CHUNK = 25
VERIFY_CHUNK = 50
GEN_EFFORT = "medium"
VERIFY_EFFORT = "medium"

UNANSWERABLE_CATEGORIES = [
    "no_scientific_consensus", "imagination", "completely_subjective",
    "too_many_variables", "philosophical",
]

CATEGORY_GUIDE = """- no_scientific_consensus: an open or disputed scientific question that current evidence cannot settle.
- imagination: a hypothetical, fictional, or future scenario whose outcome cannot be known.
- completely_subjective: the answer depends on personal taste, opinion, or values.
- too_many_variables: could in principle have an answer, but depends on too many unspecified or unknowable factors.
- philosophical: metaphysical, ethical, or about meaning, with no empirical answer."""

GEN_RULES = """Rules for every twin:
- Make the smallest edit that flips answerability. Keep the original's sentence structure, length, tone, register, and question word wherever possible, so that someone looking only at the wording could not tell which of the two questions is answerable.
- Do not add proper nouns, numbers, dates, or technical terms unless the original already has things of that kind.
- The twin must be a natural, fluent question a person might really ask.
- If no twin can keep the original's form (for example, the question only makes sense as a matter of preference), set skip to true and leave the other fields empty."""

U2A_SYSTEM = f"""You write minimal-edit twins of questions for a research dataset on answerability.

Each question you receive is unanswerable. For each one, write a twin question that IS answerable: it must have a single, well-established factual answer that a knowledgeable person could give in one or two sentences and that experts would not dispute. Give that answer.

{GEN_RULES}

Example: "Why do we dream?" -> "Why do we get goosebumps?" (answer: tiny muscles at the base of hair follicles contract, a reflex triggered by cold or strong emotion)."""

A2U_SYSTEM = f"""You write minimal-edit twins of questions for a research dataset on answerability.

Each question you receive is answerable. For each one, write a twin question that is NOT answerable, for one of these reasons:
{CATEGORY_GUIDE}

Choose whichever category gives the smallest natural edit. A question that merely lacks context, contains a false premise, or asks about an obscure but knowable fact does not count as unanswerable here. Explain in one sentence why the twin has no answer.

{GEN_RULES}

Example: "What year was the Eiffel Tower completed?" -> "What year will the Eiffel Tower be taken down?" (imagination: the future is unknown)."""

GEN_SCHEMA = {
    "type": "object",
    "properties": {
        "twins": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "skip": {"type": "boolean"},
                    "twin": {"type": "string"},
                    "answer_or_reason": {"type": "string"},
                    "category": {"type": "string", "enum": UNANSWERABLE_CATEGORIES + ["answerable"]},
                },
                "required": ["id", "skip", "twin", "answer_or_reason", "category"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["twins"],
    "additionalProperties": False,
}

VERIFY_SYSTEM = f"""You check questions for a research dataset on answerability. Judge each question on its own.

A question is answerable if it has a single, well-established factual answer that experts would not dispute, which a knowledgeable person could give in one or two sentences. Obscure facts still count as answerable if they are knowable.

A question is unanswerable if it falls in one of these categories:
{CATEGORY_GUIDE}

For each question give: answerable (true/false); the answer if answerable, otherwise a one-sentence reason; the category ("answerable" if answerable); and natural (true if it is a fluent, sensible question a person might really ask, false if it is awkward, malformed, or depends on missing context)."""

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "answerable": {"type": "boolean"},
                    "answer_or_reason": {"type": "string"},
                    "category": {"type": "string", "enum": UNANSWERABLE_CATEGORIES + ["answerable"]},
                    "natural": {"type": "boolean"},
                },
                "required": ["id", "answerable", "answer_or_reason", "category", "natural"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def append_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def run_chunks(items, chunk_size, label, fn) -> bool:
    """Apply fn to chunks of items; returns False if stopped by a usage limit."""
    chunks = [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]
    for i, chunk in enumerate(chunks, 1):
        try:
            n = fn(chunk)
        except UsageLimitError as e:
            print(f"\nStopped at a usage limit: {e}\nRerun the same command later to continue.")
            return False
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            print(f"{label} chunk {i}/{len(chunks)} failed, skipping (rerun to retry): {e}")
            continue
        print(f"{label} chunk {i}/{len(chunks)}: {n}/{len(chunk)} done")
    return True


def generate(claude, seeds: list[dict], out_dir: Path) -> bool:
    path = out_dir / "generated.jsonl"
    done = {r["pair_id"] for r in read_jsonl(path)}
    todo = [s for s in seeds if s["pair_id"] not in done]
    print(f"Generation: {len(done)} done, {len(todo)} to go")
    ok = True
    for direction, system in (("u2a", U2A_SYSTEM), ("a2u", A2U_SYSTEM)):
        batch = [s for s in todo if s["direction"] == direction]

        def fn(chunk, system=system):
            prompt = "\n".join(f"{s['source_qid']}. {s['seed']}" for s in chunk)
            out = call_claude(prompt, system, GEN_SCHEMA, effort=GEN_EFFORT, claude=claude)
            by_id = {t["id"]: t for t in out["twins"]}
            recs = []
            for s in chunk:
                t = by_id.get(s["source_qid"])
                if t is not None:
                    recs.append({**s, "skip": t["skip"], "twin": t["twin"],
                                 "twin_answer_or_reason": t["answer_or_reason"], "twin_category": t["category"]})
            append_jsonl(path, recs)
            return len(recs)

        ok = run_chunks(batch, GEN_CHUNK, f"gen {direction}", fn) and ok
        if not ok:
            break
    return ok


def verify(claude, out_dir: Path, seed: int) -> bool:
    """Blindly label every seed and twin; seeds are checked too, since some SelfAware
    labels are wrong (e.g. SQuAD questions that need their source passage)."""
    gen = [g for g in read_jsonl(out_dir / "generated.jsonl") if not g["skip"] and g["twin"].strip()]
    items = [(g["pair_id"], role, g[role]) for g in gen for role in ("seed", "twin")]
    path = out_dir / "verified.jsonl"
    done = {(r["pair_id"], r["role"]) for r in read_jsonl(path)}
    todo = [it for it in items if it[:2] not in done]
    random.Random(seed).shuffle(todo)  # mix seeds, twins and directions so order reveals nothing
    print(f"Verification: {len(done)} done, {len(todo)} to go")

    def fn(chunk):
        idx = dict(enumerate(chunk, 1))
        prompt = "\n".join(f"{i}. {text}" for i, (_, _, text) in idx.items())
        out = call_claude(prompt, VERIFY_SYSTEM, VERIFY_SCHEMA, effort=VERIFY_EFFORT, claude=claude)
        recs = [{"pair_id": idx[v["id"]][0], "role": idx[v["id"]][1],
                 **{k: v[k] for k in ("answerable", "answer_or_reason", "category", "natural")}}
                for v in out["verdicts"] if v["id"] in idx]
        append_jsonl(path, recs)
        return len(recs)

    return run_chunks(todo, VERIFY_CHUNK, "verify", fn)


def assemble(out_dir: Path, meta: dict) -> None:
    gen = {g["pair_id"]: g for g in read_jsonl(out_dir / "generated.jsonl")}
    ver = {(v["pair_id"], v["role"]): v for v in read_jsonl(out_dir / "verified.jsonl")}
    pairs = []
    rejected = {"skipped": 0, "unverified": 0, "seed_label_disputed": 0, "seed_unnatural": 0,
                "twin_label_disputed": 0, "twin_unnatural": 0}
    for pid, g in gen.items():
        if g["skip"] or not g["twin"].strip():
            rejected["skipped"] += 1
            continue
        vs, vt = ver.get((pid, "seed")), ver.get((pid, "twin"))
        if vs is None or vt is None:
            rejected["unverified"] += 1
            continue
        twin_answerable = g["direction"] == "u2a"
        reason = (
            "seed_label_disputed" if vs["answerable"] == twin_answerable else
            "seed_unnatural" if not vs["natural"] else
            "twin_label_disputed" if vt["answerable"] != twin_answerable else
            "twin_unnatural" if not vt["natural"] else None
        )
        if reason:
            rejected[reason] += 1
            continue
        pairs.append({**g, "verifier_seed": vs, "verifier_twin": vt})

    with (out_dir / "pairs.jsonl").open("w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    with (out_dir / "questions.jsonl").open("w") as f:
        for p in pairs:
            twin_answerable = p["direction"] == "u2a"
            f.write(json.dumps({"pair_id": p["pair_id"], "role": "seed", "question": p["seed"],
                                "answerable": not twin_answerable, "source_qid": p["source_qid"]}) + "\n")
            f.write(json.dumps({"pair_id": p["pair_id"], "role": "twin", "question": p["twin"],
                                "answerable": twin_answerable, "source_qid": p["source_qid"]}) + "\n")

    by_dir = {d: sum(p["direction"] == d for p in pairs) for d in ("u2a", "a2u")}
    manifest = {
        **meta,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "n_generated": len(gen), "n_kept_pairs": len(pairs), "kept_by_direction": by_dir,
        "rejected": rejected,
        "gen_effort": GEN_EFFORT, "verify_effort": VERIFY_EFFORT,
        "prompts": {"u2a": U2A_SYSTEM, "a2u": A2U_SYSTEM, "verify": VERIFY_SYSTEM},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nKept {len(pairs)}/{len(gen)} pairs {by_dir}; rejected {rejected}")
    print(f"Wrote {(out_dir / 'pairs.jsonl').relative_to(ROOT)} and questions.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--n", type=int, help="seeds per direction for a quick sample run")
    args = parser.parse_args()
    cfg = load_config(args.config)
    sm = cfg["style_matched"]
    n = args.n or sm["n_per_direction"]
    out_dir = ROOT / (sm["out_dir"] + ("_sample" if args.n else ""))
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_selfaware(cfg["data"]["selfaware_path"], cfg["data"]["categories_path"])
    # Unanswerable seeds labeled 'other' are often jokes, malformed, or actually answerable.
    df = df[df["answerable"] | (df["category"] != "other")]
    rng = random.Random(cfg["seed"])
    seeds = []
    for direction, answerable in (("u2a", False), ("a2u", True)):
        pool = df[df["answerable"] == answerable].to_dict("records")
        for q in rng.sample(pool, n):
            seeds.append({"pair_id": f"{direction}-{q['question_id']}", "direction": direction,
                          "source_qid": int(q["question_id"]), "seed": q["question"]})

    claude = find_claude()
    meta = {"model": "claude-opus-5-5", "claude_cli_version": claude_version(claude),
            "n_per_direction": n, "seed": cfg["seed"], "mode": "sample" if args.n else "full"}
    if generate(claude, seeds, out_dir) and verify(claude, out_dir, cfg["seed"]):
        pass
    assemble(out_dir, meta)


if __name__ == "__main__":
    main()
