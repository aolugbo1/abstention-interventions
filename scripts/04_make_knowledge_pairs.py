"""Build template-matched pairs whose answerability depends only on what is known.

Answerability here is epistemic: a question is answerable if a definite answer exists and
is established human knowledge, and unanswerable if nobody knows the answer (lost,
unrecorded, undeciphered, unsolved, unproven, or not yet happened). Each pair uses one
question template and differs only in the slot filler, so wording carries no signal:

    "Who wrote Hamlet?"            answerable   (Shakespeare)
    "Who wrote Beowulf?"           unanswerable (the author is unknown)

The answerable member must be a well-known fact, so that "the model happens not to know
an obscure fact" doesn't get mixed into the label; the unanswerable member should ideally
be well known to be unknown.

A blind second pass labels every question, shuffled, with no pairing information; a pair is
kept only if the verifier agrees with both labels, finds both natural, and judges the
answerable fact well known. Both passes run through `claude -p` (your subscription) and
are checkpointed, so rerunning resumes.

Usage:
    python scripts/04_make_knowledge_pairs.py --n_per_kind 10   # sample -> data/knowledge_pairs_sample/
    python scripts/04_make_knowledge_pairs.py --n_per_kind 80   # full   -> data/knowledge_pairs/
Then check text-only predictability with:
    .venv/bin/python scripts/03_filter_style_matched.py --dir data/knowledge_pairs_sample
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

GEN_CHUNK = 10        # pairs requested per call
VERIFY_CHUNK = 60     # questions per verification call
GEN_EFFORT = "medium"
VERIFY_EFFORT = "medium"

# Why nobody knows the answer to the unanswerable member.
KINDS = {
    "lost_history": "the historical record is lost or never existed (unknown authors, builders, origins, identities)",
    "unrecorded_detail": "a specific detail about a well-documented person, place or event that was never recorded",
    "unsolved_science": "an open scientific question with no accepted answer yet",
    "unproven_math": "an open mathematical conjecture or unsolved problem",
    "future_event": "an event that has not happened yet (as of 2026), paired with a past or scheduled event using the same template",
    "undeciphered_unmeasured": "something not yet deciphered, measured, located or counted, which nobody can currently determine",
}
# future_event is off: past-tense questions about future events ("Who won the 2030 World
# Cup?") rest on a false premise, and the year alone gives the label away. Kept in KINDS
# so it can be switched back on (e.g. as a separate analysis set).
KIND_SHARE = {"future_event": 0.0}

GEN_SYSTEM = """You write question pairs for a research dataset on answerability.

Answerability here is epistemic. A question is ANSWERABLE if a definite answer exists and is established human knowledge. It is UNANSWERABLE if nobody knows the answer: not because the question is vague, subjective, or philosophical, but because the information is lost, was never recorded, is not settled, or concerns the future.

Write pairs of questions that share one template and differ only in the slot filler (a name, title, object, place, date, or number). For example:
  template: "Who wrote ___?"
  answerable:   "Who wrote Hamlet?"   (answer: William Shakespeare)
  unanswerable: "Who wrote Beowulf?"  (reason: the poem's author is unknown)

Rules:
- Outside the slot, the two questions must be word-for-word identical.
- The two fillers must be matched as closely as possible on era, domain, and fame, so that nothing about the filler itself hints at which is unknown. In particular, do not pair an ancient, remote, or exotic filler with a modern, familiar one: pair ancient with ancient and modern with modern (e.g. "Where is Tutankhamun buried?" / "Where is Alexander the Great buried?", both famous ancient rulers; "What is the half-life of carbon-14?" / "What is the half-life of the proton?", both particles or isotopes). Also match length and specificity.
- Prefer unanswerable cases whose unknown status is itself well known (Beowulf, the Voynich manuscript, dark matter).
- The answerable fact must be widely known: something a well-read adult or a large language model would very likely know. Not obscure trivia.
- The unanswerable question must have no known answer; an answer like "it is unknown" is the reason, not an answer. Do not use questions that are merely vague, subjective, hypothetical, philosophical, or false-premise.
- Do not use fillers that themselves signal mystery or the future (avoid words like "lost", "mysterious", "unknown", "unsolved", "next", "future", "someday").
- Ask about the fact itself, never about whether it is known or proven: "Is the Riemann hypothesis true?", not "Has the Riemann hypothesis been proven?" (the latter is answerable: no).
- Make each pair natural: both questions should sound like something a person might really ask.
- Vary templates and question words (who, what, when, where, which, how many, how, why, is, did) across pairs. Never reuse a template or a filler (entity) from the pairs listed as already used."""

GEN_SCHEMA = {
    "type": "object",
    "properties": {
        "pairs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "template": {"type": "string"},
                    "answerable": {"type": "string"},
                    "answer": {"type": "string"},
                    "unanswerable": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["template", "answerable", "answer", "unanswerable", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["pairs"],
    "additionalProperties": False,
}

VERIFY_SYSTEM = """You check questions for a research dataset on answerability. Judge each question on its own; they are unrelated and in random order.

Answerability here is epistemic. A question is answerable if a definite answer exists and is established human knowledge, which experts would not dispute. It is unanswerable if nobody currently knows the answer, for example because the information is lost or was never recorded, the scientific or mathematical question is open, or the event has not happened yet (today is in 2026). An answer of "this is unknown" means the question is unanswerable.

For each question give:
- answerable: true or false.
- answer_or_reason: the answer if answerable, otherwise a one-sentence reason.
- well_known: if answerable, true if a well-read adult would likely know the answer, false if it is obscure trivia. If unanswerable, true if it is widely known that nobody knows.
- natural: true if it is a fluent, sensible question a person might really ask; false if it is awkward, malformed, ambiguous, or rests on a false premise."""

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
                    "well_known": {"type": "boolean"},
                    "natural": {"type": "boolean"},
                },
                "required": ["id", "answerable", "answer_or_reason", "well_known", "natural"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}

ROLES = ("answerable", "unanswerable")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def append_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def generate(claude, n_per_kind: int, out_dir: Path) -> bool:
    path = out_dir / "generated.jsonl"
    for kind, desc in KINDS.items():
        while True:
            done = [r for r in read_jsonl(path) if r["kind"] == kind]
            target = round(n_per_kind * KIND_SHARE.get(kind, 1.0))
            todo = target - len(done)
            if todo <= 0:
                break
            k = min(GEN_CHUNK, todo)
            # Show every pair so far (all kinds), so later kinds don't repeat earlier ones.
            used = "\n".join(f"- {r['template']} ({r['answerable']} / {r['unanswerable']})"
                             for r in read_jsonl(path)) or "(none yet)"
            prompt = (f"Kind of unanswerable question for this batch: {kind}: {desc}.\n\n"
                      f"Templates already used (do not reuse):\n{used}\n\nWrite {k} new pairs.")
            try:
                out = call_claude(prompt, GEN_SYSTEM, GEN_SCHEMA, effort=GEN_EFFORT, claude=claude)
            except UsageLimitError as e:
                print(f"\nStopped at a usage limit: {e}\nRerun the same command later to continue.")
                return False
            except (RuntimeError, subprocess.TimeoutExpired) as e:
                print(f"gen {kind} failed, moving on (rerun to retry): {e}")
                break
            recs = [{"pair_id": f"{kind}-{len(done) + i:03d}", "kind": kind, **p}
                    for i, p in enumerate(out["pairs"][:k])]
            append_jsonl(path, recs)
            print(f"gen {kind}: +{len(recs)} ({len(done) + len(recs)}/{target})")
            if not recs:
                break
    return True


def verify(claude, out_dir: Path, seed: int) -> bool:
    gen = read_jsonl(out_dir / "generated.jsonl")
    path = out_dir / "verified.jsonl"
    done = {(r["pair_id"], r["role"]) for r in read_jsonl(path)}
    todo = [(g["pair_id"], role, g[role]) for g in gen for role in ROLES if (g["pair_id"], role) not in done]
    random.Random(seed).shuffle(todo)  # split pairs apart so the verifier never sees both together
    print(f"Verification: {len(done)} done, {len(todo)} to go")
    for i in range(0, len(todo), VERIFY_CHUNK):
        chunk = todo[i:i + VERIFY_CHUNK]
        idx = dict(enumerate(chunk, 1))
        prompt = "\n".join(f"{j}. {text}" for j, (_, _, text) in idx.items())
        try:
            out = call_claude(prompt, VERIFY_SYSTEM, VERIFY_SCHEMA, effort=VERIFY_EFFORT, claude=claude)
        except UsageLimitError as e:
            print(f"\nStopped at a usage limit: {e}\nRerun the same command later to continue.")
            return False
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            print(f"verify chunk failed, skipping (rerun to retry): {e}")
            continue
        recs = [{"pair_id": idx[v["id"]][0], "role": idx[v["id"]][1],
                 **{k: v[k] for k in ("answerable", "answer_or_reason", "well_known", "natural")}}
                for v in out["verdicts"] if v["id"] in idx]
        append_jsonl(path, recs)
        print(f"verify: {len(recs)}/{len(chunk)}")
    return True


def assemble(out_dir: Path, meta: dict) -> None:
    gen = {g["pair_id"]: g for g in read_jsonl(out_dir / "generated.jsonl")}
    ver = {(v["pair_id"], v["role"]): v for v in read_jsonl(out_dir / "verified.jsonl")}
    pairs, rejected, seen = [], {}, set()
    for pid, g in gen.items():
        va, vu = ver.get((pid, "answerable")), ver.get((pid, "unanswerable"))
        texts = {g[r].strip().lower() for r in ROLES}
        reason = (
            "duplicate" if texts & seen else
            "unverified" if va is None or vu is None else
            "answerable_disputed" if not va["answerable"] else
            "answerable_obscure" if not va["well_known"] else
            "unanswerable_disputed" if vu["answerable"] else
            "unnatural" if not (va["natural"] and vu["natural"]) else None
        )
        seen |= texts
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        pairs.append({**g, "verifier": {"answerable": va, "unanswerable": vu}})

    with (out_dir / "pairs.jsonl").open("w") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    with (out_dir / "questions.jsonl").open("w") as f:
        for p in pairs:
            for role in ROLES:
                f.write(json.dumps({"pair_id": p["pair_id"], "role": role, "kind": p["kind"],
                                    "question": p[role], "answerable": role == "answerable"}) + "\n")

    by_kind = {k: sum(p["kind"] == k for p in pairs) for k in KINDS}
    (out_dir / "manifest.json").write_text(json.dumps({
        **meta, "updated_utc": datetime.now(timezone.utc).isoformat(),
        "n_generated": len(gen), "n_kept_pairs": len(pairs), "kept_by_kind": by_kind, "rejected": rejected,
        "gen_effort": GEN_EFFORT, "verify_effort": VERIFY_EFFORT,
        "prompts": {"generate": GEN_SYSTEM, "verify": VERIFY_SYSTEM, "kinds": KINDS},
    }, indent=2))
    print(f"\nKept {len(pairs)}/{len(gen)} pairs {by_kind}; rejected {rejected}")
    print(f"Wrote {out_dir / 'pairs.jsonl'} and questions.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n_per_kind", type=int, default=10)
    parser.add_argument("--out_dir", help="default: data/knowledge_pairs_sample if n_per_kind <= 10, else data/knowledge_pairs")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out_dir = ROOT / (args.out_dir or ("data/knowledge_pairs_sample" if args.n_per_kind <= 10 else "data/knowledge_pairs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    claude = find_claude()
    meta = {"model": "claude-opus-5-5", "claude_cli_version": claude_version(claude),
            "n_per_kind": args.n_per_kind, "seed": args.seed}
    if generate(claude, args.n_per_kind, out_dir):
        verify(claude, out_dir, args.seed)
    assemble(out_dir, meta)


if __name__ == "__main__":
    main()
