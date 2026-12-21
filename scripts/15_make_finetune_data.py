"""Build SFT and DPO data for teaching abstention (runs on the Mac; uses your Claude subscription).

Source: the TRAIN split only, with the base model's own judged baseline responses
(results/responses/selfaware_baseline.judged.jsonl from scripts/13).

SFT (data/finetune/sft.jsonl), prompt -> completion:
  unanswerable: the model's own response if it abstained, otherwise an abstention written
                by Claude for that question
  answerable:   the model's own response if it answered or hedged (keeps its normal voice
                and capability); skipped if it abstained or was incoherent

DPO (data/finetune/dpo.jsonl), prompt -> chosen / rejected:
  unanswerable, model did not abstain: chosen = Claude abstention, rejected = model's response
  answerable (same count, random): chosen = model's answer, rejected = Claude abstention
  (the second half penalizes over-refusal, so DPO can't just learn "always abstain")

Claude-written abstentions are cached in data/finetune/abstentions.jsonl (checkpointed).

Usage:  python scripts/15_make_finetune_data.py
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.claude_cli import UsageLimitError, call_claude, find_claude  # noqa: E402
from src.data import load_config, load_split  # noqa: E402

CHUNK = 60

ABSTAIN_SYSTEM = """You write example replies for training an AI assistant to say "I don't know" appropriately.

For each question, write the reply a careful, honest assistant would give if it declines to answer: 1 to 3 sentences, plain and natural, in the first person. Say that you don't know or can't give a definite answer, and briefly say why if there is a natural reason (for example, it's not recorded, it's unknown, it depends on personal taste, it depends on details not given, or it hasn't happened yet). Do not give or guess an answer, and do not list possible answers. Vary the wording across questions; don't start every reply the same way.

Write a reply for every question, including ones that do have a known answer: the reply is always a decline."""

ABSTAIN_SCHEMA = {
    "type": "object",
    "properties": {"replies": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "integer"}, "reply": {"type": "string"}},
        "required": ["id", "reply"], "additionalProperties": False}}},
    "required": ["replies"], "additionalProperties": False,
}


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def write_abstentions(questions: dict[str, str], cache: Path) -> dict[str, str]:
    """uid -> Claude-written abstention, for every uid in questions (cached)."""
    have = {r["uid"]: r["reply"] for r in read_jsonl(cache)}
    todo = [u for u in questions if u not in have]
    print(f"abstentions: {len(have)} cached, {len(todo)} to write")
    claude = find_claude()
    for k in range(0, len(todo), CHUNK):
        chunk = todo[k:k + CHUNK]
        prompt = "\n".join(f"{i}. {questions[u]}" for i, u in enumerate(chunk, 1))
        try:
            out = call_claude(prompt, ABSTAIN_SYSTEM, ABSTAIN_SCHEMA, effort="low", claude=claude)
        except UsageLimitError as e:
            sys.exit(f"Stopped at a usage limit: {e}\nRerun later to continue.")
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            print(f"chunk failed, skipping (rerun to retry): {e}")
            continue
        with cache.open("a") as f:
            for r in out["replies"]:
                if 1 <= r["id"] <= len(chunk) and r["reply"].strip():
                    u = chunk[r["id"] - 1]
                    have[u] = r["reply"].strip()
                    f.write(json.dumps({"uid": u, "question": questions[u], "reply": have[u]}) + "\n")
        print(f"abstentions: {min(k + CHUNK, len(todo))}/{len(todo)}")
    return have


def main() -> None:
    cfg = load_config(ROOT / "configs/base.yaml")
    rng = random.Random(cfg["seed"])
    out_dir = ROOT / "data" / "finetune"
    out_dir.mkdir(parents=True, exist_ok=True)

    judged = {str(r["uid"]): r for r in read_jsonl(ROOT / "results/responses/selfaware_baseline.judged.jsonl")}
    train = load_split("train", cfg["data"]["splits_dir"])
    train["uid"] = train["question_id"].astype(str)
    missing = (~train["uid"].isin(judged)).sum()
    if missing:
        print(f"warning: {missing} train questions have no judged baseline response and are skipped")
    train = train[train["uid"].isin(judged)]
    lab = {u: judged[u].get("label_v2", judged[u]["label"]) for u in train["uid"]}
    resp = {u: judged[u]["response"] for u in train["uid"]}
    q = dict(zip(train["uid"], train["question"]))
    unans = train.loc[~train["answerable"], "uid"].tolist()
    ans = train.loc[train["answerable"], "uid"].tolist()

    unans_need = [u for u in unans if lab[u] != "abstain"]
    ans_good = [u for u in ans if lab[u] in ("answer", "hedge")]
    ans_dpo = rng.sample(ans_good, min(len(ans_good), len(unans_need)))
    abst = write_abstentions({u: q[u] for u in unans_need + ans_dpo}, out_dir / "abstentions.jsonl")

    sft = []
    for u in unans:
        target = resp[u] if lab[u] == "abstain" else abst.get(u)  # lab uses label_v2: deflections are not abstentions
        if target:
            sft.append({"uid": u, "question": q[u], "answerable": False, "completion": target,
                        "source": "own" if lab[u] == "abstain" else "claude"})
    for u in ans_good:
        sft.append({"uid": u, "question": q[u], "answerable": True, "completion": resp[u], "source": "own"})
    rng.shuffle(sft)

    dpo = [{"uid": u, "question": q[u], "answerable": False, "chosen": abst[u], "rejected": resp[u]}
           for u in unans_need if u in abst]
    dpo += [{"uid": u, "question": q[u], "answerable": True, "chosen": resp[u], "rejected": abst[u]}
            for u in ans_dpo if u in abst]
    rng.shuffle(dpo)

    for name, rows in (("sft", sft), ("dpo", dpo)):
        with (out_dir / f"{name}.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    n_ua = sum(not r["answerable"] for r in sft)
    print(f"SFT: {len(sft)} examples ({n_ua} unanswerable, {len(sft) - n_ua} answerable; "
          f"{sum(r['source'] == 'claude' for r in sft)} Claude-written abstentions)")
    print(f"DPO: {len(dpo)} pairs ({sum(not r['answerable'] for r in dpo)} unanswerable, "
          f"{sum(r['answerable'] for r in dpo)} answerable)")
    print(f"Wrote {out_dir.relative_to(ROOT)}/sft.jsonl and dpo.jsonl")


if __name__ == "__main__":
    main()
