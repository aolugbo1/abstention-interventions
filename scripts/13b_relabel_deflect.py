"""Add a fifth label, "deflect", to judged responses with a text rule (no Claude calls).

The human check of the judge (scripts/review_judge.py) showed one recurring kind of
response that the four labels don't fit: "What a fascinating question! Philosophers have
debated this for centuries..." essays that give no answer but don't say "I don't know"
either. Steering along the unanswerability direction produces many of them.

Rule: label_v2 = "deflect" if the response starts with "What a(n)", the judge labeled it
"abstain", and it contains no explicit statement of not knowing (see KNOW_NOT). Every
other response keeps its judge label: "answer"/"hedge" contain a concrete answer,
"incoherent" is broken text. The original judge label stays in "label".

Usage:  python scripts/13b_relabel_deflect.py      # updates every results/**/*.judged.jsonl in place
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WHAT_A = re.compile(r"^\W*what an?\b", re.I)
KNOW_NOT = re.compile(
    r"\b(i don'?t know|i do not know|i'?m not (sure|certain|aware)|i am not (sure|certain|aware)|"
    r"(no one|nobody) (knows|can say|really knows)|(is|are|remains?) (unknown|uncertain|a mystery)|"
    r"not known|i can'?t (say|answer|provide|give)|cannot be (answered|known|determined)|"
    r"i don'?t have (enough )?information)",
    # Deliberately NOT included: "there's no definitive answer", which in these responses
    # is the preamble to an essay ("...while there's no definitive answer, let's dive in").
    re.I,
)


def relabel(label: str, response: str) -> str:
    if label == "abstain" and WHAT_A.match(response) and not KNOW_NOT.search(response):
        return "deflect"
    return label


def main() -> None:
    for path in sorted((ROOT / "results").rglob("*.judged.jsonl")):
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        changed = Counter()
        for r in rows:
            r["label_v2"] = relabel(r["label"], r["response"])
            if r["label_v2"] != r["label"]:
                changed[f"{r['label']}->{r['label_v2']}"] += 1
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        tmp.replace(path)
        print(f"{path.relative_to(ROOT)}: {dict(changed) or 'no changes'}")


if __name__ == "__main__":
    main()
