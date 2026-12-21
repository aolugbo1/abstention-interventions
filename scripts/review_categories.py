"""Hand-review the category labels in the browser with the keyboard.

Starts a small local server and opens a page showing one labeled question at a time.
Every judgment is written immediately to data/selfaware_categories_review.csv, so you
can stop at any point and pick up where you left off.

Keys:
    A or →   agree with the label
    D or ←   disagree, then press 1-6 for the correct category (or Esc to cancel)
    S        skip (unsure)
    U        undo the last judgment and go back to it

Usage:
    .venv/bin/python scripts/review_categories.py --n 50      # random spot-check of 50
    .venv/bin/python scripts/review_categories.py [--order random|unconfident] [--port 8765]

--order unconfident shows the labels Claude was not confident about first.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import threading
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data" / "selfaware_categories.csv"
REVIEW = ROOT / "data" / "selfaware_categories_review.csv"
REVIEW_FIELDS = ["question_id", "verdict", "corrected_category", "reviewed_utc"]
CATEGORIES = ["no_scientific_consensus", "imagination", "completely_subjective",
              "too_many_variables", "philosophical", "other"]
LOCK = threading.Lock()

PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Category review</title>
<style>
  :root { color-scheme: light dark; --muted: #777; --agree: #1a7f37; --disagree: #c62828; --skip: #9a6700; }
  body { font: 18px/1.5 -apple-system, system-ui, sans-serif; max-width: 760px; margin: 48px auto; padding: 0 24px; }
  .progress { color: var(--muted); font-size: 14px; display: flex; justify-content: space-between; }
  .bar { height: 4px; background: #8883; border-radius: 2px; margin: 8px 0 32px; }
  .bar > div { height: 100%; background: var(--agree); border-radius: 2px; }
  .question { font-size: 26px; line-height: 1.35; margin-bottom: 28px; }
  .label { font-size: 20px; font-weight: 600; }
  .meta { color: var(--muted); font-size: 15px; margin-top: 6px; }
  .reason { margin-top: 14px; font-style: italic; }
  .picker { margin-top: 28px; padding: 12px 16px; border: 1px solid #8885; border-radius: 8px; font-size: 16px; }
  .picker.show { border: 2px solid var(--disagree); }
  .picker div { padding: 2px 0; }
  .picker .current { color: var(--muted); }
  .picker .title { font-weight: 600; margin-bottom: 4px; }
  .keys { margin-top: 40px; color: var(--muted); font-size: 14px; }
  kbd { border: 1px solid #8887; border-bottom-width: 2px; border-radius: 4px; padding: 0 6px; font-size: 13px; }
  .flash { position: fixed; top: 16px; right: 24px; font-weight: 600; opacity: 0; transition: opacity .3s; }
  .flash.show { opacity: 1; transition: none; }
  .done { font-size: 22px; }
</style></head><body>
<div class="progress"><span id="count"></span><span id="tally"></span></div>
<div class="bar"><div id="fill"></div></div>
<div id="card">
  <div class="question" id="q"></div>
  <div class="label" id="label"></div>
  <div class="meta" id="meta"></div>
  <div class="reason" id="reason"></div>
  <div class="picker" id="picker"><div class="title" id="pickTitle"></div><div id="options"></div></div>
</div>
<div class="keys"><kbd>A</kbd>/<kbd>→</kbd> agree &nbsp; <kbd>D</kbd>/<kbd>←</kbd> disagree &nbsp;
  <kbd>S</kbd> skip &nbsp; <kbd>U</kbd> undo</div>
<div class="flash" id="flash"></div>
<script>
const CATS = CATEGORIES_JSON;
let items = [], reviewed = {}, history = [], idx = 0, picking = false;
const $ = id => document.getElementById(id);

async function load() {
  const r = await (await fetch("/data")).json();
  items = r.items; reviewed = r.reviewed;
  next(); render();
}
function next() { while (idx < items.length && reviewed[items[idx].question_id]) idx++; }
function render() {
  const n = Object.keys(reviewed).length, total = items.length;
  const t = { agree: 0, disagree: 0, skip: 0 };
  Object.values(reviewed).forEach(v => t[v.verdict]++);
  $("count").textContent = `${n} / ${total} reviewed`;
  $("tally").textContent = `agree ${t.agree} · disagree ${t.disagree} · skip ${t.skip}` +
    (t.agree + t.disagree ? ` · agreement ${(100 * t.agree / (t.agree + t.disagree)).toFixed(0)}%` : "");
  $("fill").style.width = `${100 * n / total}%`;
  if (idx >= items.length) { $("card").innerHTML = '<div class="done">All done. Results are saved.</div>'; return; }
  const it = items[idx];
  $("q").textContent = it.question;
  $("label").textContent = it.category.replaceAll("_", " ");
  $("meta").textContent = (it.confident === "True" ? "confident" : "not confident") +
    (it.second_category && it.second_category !== "none" ? ` · second choice: ${it.second_category.replaceAll("_", " ")}` : "");
  $("reason").textContent = it.reason;
  $("picker").classList.toggle("show", picking);
  $("pickTitle").innerHTML = picking ? 'Correct category? Press 1–6 &nbsp;<span class="meta"><kbd>Esc</kbd> cancel</span>'
                                     : 'Categories <span class="meta">(after <kbd>D</kbd>, press the number of the right one)</span>';
  $("options").innerHTML = CATS.map((c, i) =>
    `<div class="${c === it.category ? "current" : ""}"><kbd>${i + 1}</kbd> ${c.replaceAll("_", " ")}` +
    (c === it.category ? " (current label)" : "") + "</div>").join("");
}
function flash(text, color) {
  const f = $("flash"); f.textContent = text; f.style.color = color;
  f.classList.add("show"); setTimeout(() => f.classList.remove("show"), 50);
}
async function save(verdict, corrected = "") {
  const it = items[idx];
  const res = await fetch("/review", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question_id: it.question_id, verdict, corrected_category: corrected }) });
  if (!res.ok) { flash("save failed", "var(--disagree)"); return; }
  reviewed[it.question_id] = { verdict }; history.push(idx);
  flash(verdict + (corrected ? ` → ${corrected.replaceAll("_", " ")}` : ""), `var(--${verdict})`);
  picking = false; next(); render();
}
async function undo() {
  if (!history.length) return;
  const back = history.pop();
  const res = await fetch("/undo", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question_id: items[back].question_id }) });
  if (!res.ok) { flash("undo failed", "var(--disagree)"); history.push(back); return; }
  delete reviewed[items[back].question_id]; idx = back; picking = false;
  flash("undone", "var(--muted)"); render();
}
document.addEventListener("keydown", e => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "u") return undo();
  if (idx >= items.length) return;
  if (picking) {
    if (k === "escape") { picking = false; render(); }
    const n = parseInt(k);
    if (n >= 1 && n <= CATS.length) {
      if (CATS[n - 1] === items[idx].category) { flash("that's the current label", "var(--muted)"); return; }
      save("disagree", CATS[n - 1]);
    }
    return;
  }
  if (k === "a" || k === "arrowright") save("agree");
  else if (k === "d" || k === "arrowleft") { picking = true; render(); }
  else if (k === "s") save("skip");
});
load();
</script></body></html>"""


def read_reviews() -> dict[str, dict]:
    if not REVIEW.exists():
        return {}
    with REVIEW.open() as f:
        return {r["question_id"]: r for r in csv.DictReader(f)}


def write_reviews(reviews: dict[str, dict]) -> None:
    tmp = REVIEW.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_FIELDS)
        w.writeheader()
        w.writerows(reviews.values())
    tmp.replace(REVIEW)


def make_handler(items: list[dict]):
    page = PAGE.replace("CATEGORIES_JSON", json.dumps(CATEGORIES)).encode()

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
                    reviewed = {k: {"verdict": v["verdict"]} for k, v in read_reviews().items()}
                self.send(json.dumps({"items": items, "reviewed": reviewed}).encode(), "application/json")
            else:
                self.send(b"not found", "text/plain", 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            qid = str(body["question_id"])
            with LOCK:
                reviews = read_reviews()
                if self.path == "/review" and body["verdict"] in ("agree", "disagree", "skip"):
                    reviews[qid] = {"question_id": qid, "verdict": body["verdict"],
                                    "corrected_category": body.get("corrected_category", ""),
                                    "reviewed_utc": datetime.now(timezone.utc).isoformat()}
                elif self.path == "/undo":
                    reviews.pop(qid, None)
                else:
                    return self.send(b"bad request", "text/plain", 400)
                write_reviews(reviews)
            self.send(b"ok", "text/plain")

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--order", choices=["random", "unconfident"], default="random")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, help="review only the first N (default: all)")
    args = parser.parse_args()

    with LABELS.open() as f:
        items = list(csv.DictReader(f))
    for it in items:
        it["question_id"] = str(it["question_id"])
    random.Random(args.seed).shuffle(items)
    if args.order == "unconfident":
        items.sort(key=lambda it: it["confident"] == "True")  # stable: shuffled within each group
    if args.n:
        items = items[:args.n]

    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(items))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Reviewing {len(items)} labels at {url}\nSaving to {REVIEW.relative_to(ROOT)}. Ctrl+C to stop.")
    threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Reviews are saved.")


if __name__ == "__main__":
    main()
