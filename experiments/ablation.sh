#!/bin/bash
# Every run of the reward comparison, one after another. Can be stopped and started again.
#   bash experiments/ablation.sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH= PYTHONWARNINGS=ignore HF_HUB_OFFLINE=1
STEPS=25
evaluate() {  # evaluate <folder for the result> [--adapter ...]
    local out=$1; shift
    [ -f "$out/run.json" ] || .venv/bin/python -m rlsandbox.eval.evaluate --split validation --seed 10 --out "$out" "$@"
}
evaluate runs/abl-base-val
for seed in 0 1 2; do
    for reward in outcome full; do
        out=runs/abl-$reward-s$seed
        if [ ! -d "$out/checkpoint-$STEPS" ]; then
            resume=$([ -f "$out/settings.json" ] && echo --resume || true)
            .venv/bin/python -m rlsandbox.train.grpo --reward $reward --mix toy=64,project=128,mbpp=128 \
                --steps $STEPS --save-every 5 --seed $seed --out "$out" $resume
        fi
        evaluate "$out-val" --adapter "$out/checkpoint-$STEPS"
        echo "DONE $out"
    done
done
.venv/bin/python experiments/ablation.py runs/abl-outcome runs/abl-full
