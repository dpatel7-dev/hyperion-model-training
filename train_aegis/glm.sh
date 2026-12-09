#!/usr/bin/env bash
# Phaethon-Code-Aegis: GLM-5.3 (743B, 39B active) learns from its own fixes that passed the tests, with LoRA, on a RunPod
# Instant Cluster (2 nodes x 8 B200 = 16 GPUs), with ms-swift's Megatron trainer.
#
#   bash train_aegis/glm.sh check        what's here: GPUs, disk, the token, ms-swift (changes nothing)
#   bash train_aegis/glm.sh smoke        a few steps on GLM-5.3-Flash on ONE node: proves the whole pipeline cheaply
#   bash train_aegis/glm.sh data         the practice data (train_code's verified fixes + the tool conversations)
#   bash train_aegis/glm.sh train        the real run (run it on EVERY node: NODE_RANK=0 on the first, 1 on the second)
#   bash train_aegis/glm.sh export       the LoRA in Hugging Face's format, uploaded to your private repo
#   DRY=1 bash train_aegis/glm.sh train  only print the commands
#
# Every node needs: HF_TOKEN (a "Write" token, used here and not kept), and for train: MASTER_ADDR (the first node's
# address), NODE_RANK, NNODES (2). RunPod's Instant Clusters set PRIMARY_ADDR / NODE_RANK / NUM_NODES; they're used
# when the others aren't set.
set -euo pipefail
cd "$(dirname "$0")/.."

STEP=${1:-check}
BASE=${BASE:-zai-org/GLM-5.3-BF16}           # (LoRA trains on the bfloat16 weights; the served model is the FP8 one)
SMOKE=${SMOKE:-zai-org/GLM-5.3-Flash-BF16}
OUT=${OUT:-out-aegis/code}
DATA=${DATA:-$OUT/data/train-swift.jsonl}
HF_REPO=${HF_REPO:-$(python3 -c "from common import lines; print(lines.LINES['aegis']['hf']['code'])")}
HF_USER=${HF_USER:-dpateldev7}
NNODES=${NNODES:-${NUM_NODES:-2}}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-${PRIMARY_ADDR:-127.0.0.1}}
GPUS=${GPUS:-$( (nvidia-smi -L 2>/dev/null || true) | wc -l)}
read -r RANK ALPHA LR EPOCHS MOST < <(python3 -c "
from common import lines; c = lines.LINES['aegis']['code']; print(c['rank'], c['alpha'], c['lr'], c['epochs'], c['most'])")

run() { echo "+ $*"; if [ "${DRY:-0}" != 1 ]; then "$@"; fi; }
say() { printf '\n== %s\n' "$*"; }

check() {
  say "What's here"
  echo "GPUs on this node: $GPUS (the real run wants 8 a node, 2 nodes; the smoke test 8 on one)"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | sort | uniq -c || echo "  (no nvidia-smi: not a GPU machine)"
  echo "Disk free here: $(df -h . | awk 'NR==2 {print $4}') (GLM-5.3's bfloat16 weights are about 1.5 TB: a network volume of 2 TB+)"
  [ -n "${HF_TOKEN:-}" ] && echo "HF_TOKEN: set" || echo "HF_TOKEN: missing (export HF_TOKEN=... a Write token)"
  if command -v megatron >/dev/null; then echo "ms-swift's megatron: $(python3 -c 'import swift; print(swift.__version__)')"
  else echo "ms-swift: not installed. pip install 'ms-swift[megatron]' (and transformer-engine; see ms-swift's Megatron-SWIFT quick start)"; fi
}

data() {
  say "Practice: GLM-5.3 tries the coding tasks, and only the fixes that pass the tests are kept"
  echo "(train_code/all.py does this with the brain served by vLLM; on the cluster, serve GLM-5.3 first, then:)"
  run env HYPERION_LINE=aegis python3 train_code/tasks.py --out "$OUT"
  run env HYPERION_LINE=aegis PHAETHON_BRAIN_URL="${PHAETHON_BRAIN_URL:-http://127.0.0.1:8000/v1}" python3 train_code/practice.py --out "$OUT"
  run python3 train_aegis/phaethon_data.py --out "$OUT/data" --swift
  run python3 train_aegis/code_data.py --practice "$OUT/practice.jsonl" --into "$OUT/data/train-swift.jsonl"
}

train_cmd() {   # $1: the model, $2: nodes, $3: tensor parallel, $4: expert parallel, $5: pipeline, $6: max steps (0: epochs)
  local steps=()
  [ "$6" != 0 ] && steps=(--max_steps "$6")
  run env NPROC_PER_NODE="$GPUS" NNODES="$2" NODE_RANK="$NODE_RANK" MASTER_ADDR="$MASTER_ADDR" MASTER_PORT=29500 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    megatron sft \
      --model "$1" \
      --dataset "$DATA" \
      --train_type lora --lora_rank "$RANK" --lora_alpha "$ALPHA" --target_modules all-linear \
      --tensor_model_parallel_size "$3" --expert_model_parallel_size "$4" --expert_tensor_parallel_size 1 --pipeline_model_parallel_size "$5" \
      --sequence_parallel true --context_parallel_size 1 \
      --micro_batch_size 1 --global_batch_size 64 --packing true \
      --max_length "$MOST" --lr "$LR" --lr_warmup_fraction 0.03 --min_lr "$(python3 -c "print('%g' % ($LR / 10))")" \
      --max_epochs "$EPOCHS" "${steps[@]}" \
      --recompute_granularity full --recompute_method uniform --recompute_num_layers 1 \
      --moe_permute_fusion true --moe_grouped_gemm true --moe_shared_expert_overlap true --moe_aux_loss_coeff 1e-3 \
      --save "$OUT/megatron" --save_interval 200 --eval_interval 200 \
      --no_save_optim true --no_save_rng true --dataloader_num_workers 8 --dataset_num_proc 16
}

case "$STEP" in
  check) check ;;
  data) data ;;
  smoke)
    check
    say "Smoke test: 20 steps of GLM-5.3-Flash on this node (about an hour, one node's price)"
    [ -f "$DATA" ] || python3 train_aegis/phaethon_data.py --only mcp --mcp 400 --out "$OUT/data" --swift
    NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 train_cmd "$SMOKE" 1 2 4 1 20
    say "If that finished without errors, the real run will too (same steps, bigger model, two nodes)." ;;
  train)
    check
    [ -f "$DATA" ] || { echo "No practice data at $DATA: bash train_aegis/glm.sh data"; exit 1; }
    say "GLM-5.3 LoRA (rank $RANK) on $NNODES nodes: this node is $NODE_RANK"
    train_cmd "$BASE" "$NNODES" 4 8 "$NNODES" 0 ;;
  export)
    say "The LoRA, in Hugging Face's format (not merged: vLLM serves it on top of GLM-5.3)"
    last=$(ls -d "$OUT"/megatron/*/ 2>/dev/null | sort | tail -1)
    [ -n "$last" ] || { echo "Nothing trained in $OUT/megatron yet."; exit 1; }
    run env NPROC_PER_NODE="$GPUS" megatron export --adapter_load "$last" --to_hf true --merge_lora false \
      --tensor_model_parallel_size 4 --expert_model_parallel_size 2 --torch_dtype bfloat16 --save "$OUT/lora-hf"
    run python3 -c "
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
repo = '$HF_USER/$HF_REPO'
api.create_repo(repo, private=True, exist_ok=True)
api.upload_folder(folder_path='$OUT/lora-hf', repo_id=repo, commit_message='Phaethon-Code-Aegis: a new LoRA')
print('uploaded to', repo, '(private)')"
    say "Then: python3 train_aegis/improve.py propose --model phaethon-code-aegis ... (it waits for your approval)" ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac
