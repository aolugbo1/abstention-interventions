# abstention-interventions

Does the answerability direction in Llama 3.1 8B Instruct causally drive abstention? This
repo extends an earlier LessWrong post (a linear probe finds answerability at 0.974
balanced accuracy at layer 15, yet the model abstains on only 24% of unanswerable
SelfAware questions) with steering, LoRA SFT/DPO for abstention, and ablating the
direction in the fine-tuned models.

## Pipeline

| Step | Where | Script |
|---|---|---|
| Label SelfAware's unanswerable questions by category | Mac (Claude subscription) | `scripts/00_label_categories.py` |
| Splits (held-out categories: imagination, too_many_variables) | Mac | `python -m src.data` |
| Text-only baselines | Mac | `scripts/01_text_baseline.py` |
| Template-matched knowledge pairs, and their text-only check | Mac (Claude subscription) | `scripts/04_make_knowledge_pairs.py`, `scripts/03_filter_style_matched.py --dir data/knowledge_pairs` |
| Activations and baseline responses | GPU | `scripts/10_collect.py` |
| Probes, transfer to knowledge pairs, directions | GPU box (CPU is enough) | `scripts/11_probe_directions.py` |
| Steering sweep and random controls | GPU | `scripts/12_steer.py` |
| Judge responses (abstain / hedge / answer / incoherent) | Mac (Claude subscription) | `scripts/13_judge.py` |

## Running the GPU steps on a rented box (Vast.ai)

Rent an RTX 4090 (24 GB) for activations and steering. Use 48 GB or more (A6000,
L40S, A100) if the same box will also do SFT/DPO. Pick a recent PyTorch image with
60 GB+ of disk.

1. Copy the repo, data included, from your Mac (`data/` is gitignored, so `git clone` won't bring it):

       rsync -avz -e "ssh -p PORT" --exclude .venv --exclude results \
           ~/Desktop/abstention-interventions/ root@HOST:~/abstention-interventions/

2. On the box:

       cd ~/abstention-interventions
       HF_TOKEN=hf_... bash scripts/vast_setup.sh
       python scripts/10_collect.py --limit 32          # smoke test

3. Full runs, inside `tmux` so they survive a dropped SSH connection:

       python scripts/10_collect.py 2>&1 | tee logs/10_collect.log
       python scripts/11_probe_directions.py 2>&1 | tee logs/11_probe.log
       python scripts/12_steer.py 2>&1 | tee logs/12_steer.log

4. Copy the small results back to the Mac (activations stay on the box, ~1 GB):

       rsync -avz -e "ssh -p PORT" --exclude acts \
           root@HOST:~/abstention-interventions/results/ ~/Desktop/abstention-interventions/results/

5. Judge on the Mac:

       .venv/bin/python scripts/13_judge.py results/responses/selfaware_baseline.jsonl
       .venv/bin/python scripts/13_judge.py results/steering/val.jsonl --chunk 100

## Second GPU session: everything else (steering follow-ups, fine-tuning, OLMo)

Rent **one 48 GB GPU** (A6000, L40S or A100), with 100 GB+ of disk and the same PyTorch
image. It takes about 3–4 hours; set the auto-stop timer to 5 hours.

1. Copy the repo **including `results/`** from the Mac, because the box needs the judged baseline and the first session's steering results:

       rsync -avz -e "ssh -p PORT" --exclude .venv ~/Desktop/abstention-interventions/ root@HOST:~/abstention-interventions/

2. On the box:

       cd ~/abstention-interventions
       HF_TOKEN=hf_... bash scripts/vast_setup.sh
       bash scripts/gpu_stage2.sh            # in tmux; prints one line per step

   Each step logs to `logs/<step>.log`. If anything fails, rerun the same command;
   finished steps are skipped.

3. Copy the results back (activations stay on the box; the adapters, ~200 MB, come back):

       rsync -avz -e "ssh -p PORT" --exclude acts \
           root@HOST:~/abstention-interventions/results/ ~/Desktop/abstention-interventions/results/
