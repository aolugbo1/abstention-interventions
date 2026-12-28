# abstention-interventions

Code for the LessWrong post *Fine-tuning makes Llama rely on its answerability direction to avoid hallucinating*, a follow-up to [Abstention Geometry](https://www.lesswrong.com/posts/HAta2pmBxhTuCeH7Y/abstention-geometry-knowledge-and-behaviour-are-dissociable).

Models: Llama 3.1 8B Instruct (all experiments) and OLMo-2 1B Instruct (probing and steering only).

## Layout

```
configs/           base.yaml (Llama), olmo.yaml (OLMo)
data/              SelfAware (Apache 2.0), category labels, splits, knowledge pairs, fine-tuning data
src/               data loading, generation, hooks (capture / steer / ablate), directions, judge, LoRA training
scripts/           the pipeline, in order
figures/           figures in the post
results/summary/   tables behind the post's numbers
```

## Pipeline

Steps marked *Claude* call `claude -p` (a Claude subscription). Steps marked *GPU* need one 48 GB GPU (about 4 hours in total). The rest run on a laptop.

| Step | Script | Runs on |
|---|---|---|
| Label SelfAware's unanswerable categories | `00_label_categories.py` | Claude |
| Make splits (held out: imagination, too_many_variables) | `python -m src.data` | laptop |
| Text-only classifiers on SelfAware | `01_text_baseline.py` | laptop |
| Generate and verify knowledge pairs | `04_make_knowledge_pairs.py --n_per_kind 80` | Claude |
| Text-only classifiers on the knowledge pairs | `05_check_pairs_text.py` | laptop |
| Activations and baseline responses | `10_collect.py` | GPU |
| Label responses (abstain / hedge / answer / incoherent) | `13_judge.py <file.jsonl> --chunk 100` | Claude |
| Add the rule-based "deflect" label | `13b_relabel_deflect.py` | laptop |
| Probes and difference-of-means directions | `11_probe_directions.py` | GPU |
| Steering, plus random-direction controls | `12_steer.py` | GPU |
| Build SFT and DPO data (train split only) | `15_make_finetune_data.py` | Claude |
| LoRA SFT and DPO | `16_train.py --method sft` / `--method dpo` | GPU |
| Evaluate fine-tuned models, recompute the direction | `17_eval_finetuned.py [--adapter results/adapters/<m>]` | GPU |
| Ablation (base and fine-tuned models) | `14_ablate.py [--adapter ...]` | GPU |
| Summary tables | `18_analyze.py finetuned ablation steering --files ...` | laptop |
| Figures | `19_figures.py`, `20_schematic.py` | laptop |

Every response file is judged with `13_judge.py` and then relabelled with `13b_relabel_deflect.py` before the analysis steps.

`scripts/gpu_stage2.sh` runs all the GPU steps in order once the baseline responses are judged and the fine-tuning data is built. To run it on a rented box:

```bash
HF_TOKEN=hf_... bash scripts/vast_setup.sh
bash scripts/gpu_stage2.sh      # resumable; logs to logs/
```

## Setup

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
```
