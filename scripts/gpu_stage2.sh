#!/usr/bin/env bash
# Second GPU session: everything that's left on the GPU, in priority order.
# Run from the repo root on the box, inside tmux:
#     bash scripts/gpu_stage2.sh
# Every step resumes (skips finished work), so rerunning after a crash is safe. A failed
# step is logged and the script moves on; a summary at the end lists any failures.
# CONFIG / OLMO_CONFIG can be overridden (used for the tiny-model test).
set -uo pipefail

CONFIG=${CONFIG:-configs/base.yaml}
OLMO_CONFIG=${OLMO_CONFIG:-configs/olmo.yaml}
RES=$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG')).get('results_dir', 'results'))")
mkdir -p logs
FAILED=()

run() {  # run <log name> <command...>
    local name=$1; shift
    echo "=== $(date +%H:%M:%S) $name: $*"
    if "$@" > "logs/$name.log" 2>&1; then
        echo "    done ($(tail -n 1 "logs/$name.log" | cut -c1-100))"
    else
        echo "    FAILED, see logs/$name.log"
        FAILED+=("$name")
    fi
}

# --- Llama: directions (incl. correct-abstention, needs the judged baseline copied up) ---
run 10_collect     python scripts/10_collect.py --config "$CONFIG"
run 11_probe       python scripts/11_probe_directions.py --config "$CONFIG" --skip_cv

# --- Llama: steering. Finished settings from the first session are skipped. ---
run 12_val_grid    python scripts/12_steer.py --config "$CONFIG"
run 12_val_random  python scripts/12_steer.py --config "$CONFIG" --random_at 16
run 12_val_ca      python scripts/12_steer.py --config "$CONFIG" --direction correct_abstention
run 12_kp_grid     python scripts/12_steer.py --config "$CONFIG" --eval_set knowledge_pairs --layers 14 16 18
run 12_kp_ca       python scripts/12_steer.py --config "$CONFIG" --eval_set knowledge_pairs --layers 14 16 18 --direction correct_abstention

# --- Llama: ablation in the base model ---
run 14_base_val    python scripts/14_ablate.py --config "$CONFIG" --eval_set val
run 14_base_kp     python scripts/14_ablate.py --config "$CONFIG" --eval_set knowledge_pairs

# --- Llama: fine-tuning, then evaluation and ablation of each fine-tuned model ---
run 16_sft         python scripts/16_train.py --config "$CONFIG" --method sft
run 16_dpo         python scripts/16_train.py --config "$CONFIG" --method dpo
run 17_base        python scripts/17_eval_finetuned.py --config "$CONFIG"
for m in sft dpo; do
    if [ -f "$RES/adapters/$m/adapter_config.json" ]; then
        run "17_$m"     python scripts/17_eval_finetuned.py --config "$CONFIG" --adapter "$RES/adapters/$m"
        run "14_${m}_val" python scripts/14_ablate.py --config "$CONFIG" --adapter "$RES/adapters/$m" --eval_set val
        run "14_${m}_kp"  python scripts/14_ablate.py --config "$CONFIG" --adapter "$RES/adapters/$m" --eval_set knowledge_pairs
    else
        echo "=== no $m adapter, skipping its evaluation"; FAILED+=("17_$m")
    fi
done

# --- OLMo-2 1B replication: probe + answerability steering (judge on the Mac afterwards) ---
run olmo_10        python scripts/10_collect.py --config "$OLMO_CONFIG" --only selfaware knowledge_pairs
run olmo_11        python scripts/11_probe_directions.py --config "$OLMO_CONFIG"
run olmo_12_val    python scripts/12_steer.py --config "$OLMO_CONFIG"
run olmo_12_kp     python scripts/12_steer.py --config "$OLMO_CONFIG" --eval_set knowledge_pairs --layers 6 8 10

echo
if [ ${#FAILED[@]} -eq 0 ]; then
    echo "ALL STEPS DONE $(date +%H:%M:%S)"
else
    echo "DONE WITH FAILURES: ${FAILED[*]}  (rerun this script to retry them; finished work is skipped)"
fi
