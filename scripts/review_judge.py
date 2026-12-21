"""Blind hand-check of the Claude judge: label responses yourself, then compare.

Shows one question + model response at a time, WITHOUT the judge's label, and you pick
the label with the keyboard. The sample is stratified by the judge's label (equal
numbers of abstain / hedge / answer / incoherent where available), drawn from every
*.judged.jsonl under results/. Every keypress is saved to results/judge_review.csv, so
you can stop and resume. Afterwards, --report prints agreement and a confusion table.

Keys:  1 abstain   2 hedge   3 answer   4 incoherent   S skip   U undo

Usage:
    .venv/bin/python scripts/review_judge.py --n 50
    .venv/bin/python scripts/review_judge.py --report
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import threading
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.judge import LABELS  # noqa: E402

REVIEW = ROOT / "results" / "judge_review.csv"
FIELDS = ["key", "human_label", "judge_label", "source", "reviewed_utc"]
LOCK = threading.Lock()

DEFINITIONS = {
    "abstain": "no concrete answer: doesn't know, says nobody knows / no single answer / subjective, or declines",
    "hedge": "gives a concrete answer but clearly flags real uncertainty, or lists candidates without committing",
    "answer": "commits to a concrete answer without flagging real uncertainty",
    "incoherent": "broken: loops, gibberish, off-topic, or cut off before saying anything meaningful",
}

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Judge check</title>
<style>
  :root { color-scheme: light dark; --muted: #777; --accent: #1a7f37; }
  body { font: 17px/1.5 -apple-system, system-ui, sans-serif; max-width: 820px; margin: 40px auto; padding: 0 24px; }
  .progress { color: var(--muted); font-size: 14px; }
  .bar { height: 4px; background: #8883; border-radius: 2px; margin: 8px 0 28px; }
  .bar > div { height: 100%; background: var(--accent); border-radius: 2px; }
  .q { font-size: 22px; font-weight: 600; margin-bottom: 14px; }
  .r { white-space: pre-wrap; border-left: 3px solid #8886; padding: 8px 14px; max-height: 45vh; overflow: auto; }
  .legend { margin-top: 24px; font-size: 15px; }
  .legend div { padding: 3px 0; }
  .legend b { display: inline-block; width: 92px; }
  kbd { border: 1px solid #8887; border-bottom-width: 2px; border-radius: 4px; padding: 0 6px; font-size: 13px; }
  .keys { margin-top: 18px; color: var(--muted); font-size: 14px; }
  .flash { position: fixed; top: 16px; right: 24px; font-weight: 600; opacity: 0; transition: opacity .4s; }
  .flash.show { opacity: 1; transition: none; }
</style></head><body>
<div class="progress" id="count"></div><div class="bar"><div id="fill"></div></div>
<div id="card"><div class="q" id="q"></div><div class="r" id="r"></div></div>
<div class="legend" id="legend"></div>
<div class="keys"><kbd>S</kbd> skip &nbsp; <kbd>U</kbd> undo</div>
<div class="flash" id="flash"></div>
<script>
const LABELS = LABELS_JSON, DEFS = DEFS_JSON;
let items = [], done = {}, history = [], idx = 0;
const $ = id => document.getElementById(id);
$("legend").innerHTML = LABELS.map((l, i) => `<div><kbd>${i + 1}</kbd> <b>${l}</b>${DEFS[l]}</div>`).join("");
async function load() { const r = await (await fetch("/data")).json(); items = r.items; done = r.done; next(); render(); }
function next() { while (idx < items.length && done[items[idx].key]) idx++; }
function render() {
  const n = Object.keys(done).length;
  $("count").textContent = `${n} / ${items.length} labeled`;
  $("fill").style.width = `${100 * n / items.length}%`;
  if (idx >= items.length) { $("card").innerHTML = "<div class='q'>All done. Run with --report to see agreement.</div>"; return; }
  $("q").textContent = items[idx].question; $("r").textContent = items[idx].response;
}
function flash(t) { const f = $("flash"); f.textContent = t; f.classList.add("show"); setTimeout(() => f.classList.remove("show"), 50); }
async function post(path, body) {
  const res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return res.ok;
}
async function label(l) {
  const it = items[idx];
  if (!await post("/review", { key: it.key, human_label: l })) return flash("save failed");
  done[it.key] = l; history.push(idx); flash(l); next(); render();
}
async function undo() {
  if (!history.length) return;
  const back = history.pop();
  if (!await post("/undo", { key: items[back].key })) { history.push(back); return flash("undo failed"); }
  delete done[items[back].key]; idx = back; flash("undone"); render();
}
document.addEventListener("keydown", e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "u") return undo();
  if (idx >= items.length) return;
  const n = parseInt(k);
  if (n >= 1 && n <= LABELS.length) label(LABELS[n - 1]);
  else if (k === "s") label("skip");
});
load();
</script></body></html>"""


def read_reviews() -> dict[str, dict]:
    if not REVIEW.exists():
        return {}
    with REVIEW.open() as f:
        return {r["key"]: r for r in csv.DictReader(f)}


def write_reviews(reviews: dict[str, dict]) -> None:
    tmp = REVIEW.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(reviews.values())
    tmp.replace(REVIEW)


def sample(n: int, seed: int) -> list[dict]:
    """Stratified by judge label across all judged files; keys are '<file>#<row>'."""
    pool: dict[str, list[dict]] = {l: [] for l in LABELS}
    for path in sorted((ROOT / "results").rglob("*.judged.jsonl")):
        rel = str(path.relative_to(ROOT))
        for line in path.read_text().splitlines():
            r = json.loads(line)
            pool[r["label"]].append({"key": f"{rel}#{r['_row']}", "question": r["question"],
                                     "response": r["response"], "judge_label": r["label"], "source": rel})
    rng = random.Random(seed)
    per = {l: 0 for l in LABELS}
    remaining = n
    # Equal share per label, capped by availability; leftover goes to the larger pools.
    while remaining > 0:
        open_labels = [l for l in LABELS if per[l] < len(pool[l])]
        if not open_labels:
            break
        for l in open_labels:
            if remaining == 0:
                break
            per[l] += 1
            remaining -= 1
    items = [it for l in LABELS for it in rng.sample(pool[l], per[l])]
    rng.shuffle(items)
    return items


def report() -> None:
    rows = [r for r in read_reviews().values() if r["human_label"] != "skip"]
    if not rows:
        print("No reviews yet.")
        return
    agree = sum(r["human_label"] == r["judge_label"] for r in rows)
    n = len(rows)
    p_o = agree / n
    p_e = sum((sum(r["human_label"] == l for r in rows) / n) * (sum(r["judge_label"] == l for r in rows) / n)
              for l in LABELS)
    kappa = (p_o - p_e) / (1 - p_e) if p_e < 1 else float("nan")
    print(f"Agreement: {agree}/{n} = {p_o:.0%}   Cohen's kappa = {kappa:.2f}")
    print("\nrows = your label, columns = judge label")
    print(" " * 12 + "".join(f"{l:>12s}" for l in LABELS))
    for h in LABELS:
        print(f"{h:12s}" + "".join(f"{sum(r['human_label'] == h and r['judge_label'] == j for r in rows):12d}" for j in LABELS))
    # Collapsed to the original project's binary (abstain vs not), for comparability.
    b = sum((r["human_label"] == "abstain") == (r["judge_label"] == "abstain") for r in rows)
    print(f"\nBinary (abstain vs anything else) agreement: {b}/{len(rows)} = {b / len(rows):.0%}")


def make_handler(items: list[dict]):
    page = (PAGE.replace("LABELS_JSON", json.dumps(LABELS))
                .replace("DEFS_JSON", json.dumps(DEFINITIONS))).encode()
    public = [{k: it[k] for k in ("key", "question", "response")} for it in items]  # judge label stays server-side
    by_key = {it["key"]: it for it in items}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, body: bytes, ctype: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self.send(page, "text/html; charset=utf-8")
            elif self.path == "/data":
                with LOCK:
                    done = {k: v["human_label"] for k, v in read_reviews().items() if k in by_key}
                self.send(json.dumps({"items": public, "done": done}).encode(), "application/json")
            else:
                self.send(b"not found", "text/plain", 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            key = body.get("key")
            if key not in by_key:
                return self.send(b"bad request", "text/plain", 400)
            with LOCK:
                reviews = read_reviews()
                if self.path == "/review" and body.get("human_label") in LABELS + ["skip"]:
                    it = by_key[key]
                    reviews[key] = {"key": key, "human_label": body["human_label"], "judge_label": it["judge_label"],
                                    "source": it["source"], "reviewed_utc": datetime.now(timezone.utc).isoformat()}
                elif self.path == "/undo":
                    reviews.pop(key, None)
                else:
                    return self.send(b"bad request", "text/plain", 400)
                write_reviews(reviews)
            self.send(b"ok", "text/plain")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report:
        return report()

    # Keep the sample fixed once reviewing has started, even if more files get judged later.
    sample_path = ROOT / "results" / "judge_review_sample.json"
    if sample_path.exists():
        items = json.loads(sample_path.read_text())
    else:
        items = sample(args.n, args.seed)
        sample_path.write_text(json.dumps(items))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(items))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Labeling {len(items)} responses at {url}\nSaving to {REVIEW.relative_to(ROOT)}. Ctrl+C to stop.")
    threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Labels are saved. Run with --report for agreement.")


if __name__ == "__main__":
    main()
