#!/usr/bin/env bash
# Run only inside an isolated machine with a dedicated GPU.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${LLAMA_CPP:?Set LLAMA_CPP to the llama.cpp source checkout}"
export LLAMA_SERVER="${LLAMA_SERVER:-$LLAMA_CPP/build/bin/llama-server}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
config="${QWEN_CONFIG:-$PWD/models/config}"
test -x "$LLAMA_SERVER"
test -s "$config/config.json"
python -c 'import sys;sys.exit(not __debug__)'
mkdir -p runs
run=$(mktemp -d "$PWD/runs/grpo-XXXXXXXX")
echo "Outputs in $run"
cargo test --locked --offline
python -m rlvr.tasks "$run"
for round in 1 2; do
    dir="$run/round$round"
    python -u -m rlvr.rollout "$run" "$round"
    CUDA_VISIBLE_DEVICES="" python -m rlvr.rollout "$run" "$round" --replay | tee "$dir/replay.log"
    python -u -m rlvr.learn "$run" "$round"
    CUDA_VISIBLE_DEVICES="" python "$LLAMA_CPP/convert_lora_to_gguf.py" \
        --base "$config" --outtype f32 --outfile "$dir/split.gguf" "$dir/result/adapter"
    python adapter_gguf.py "$dir/split.gguf" "$dir/policy.gguf"
    python -m rlvr.check_export "$dir/result" "$dir/policy.gguf" | tee "$dir/audit.log"
done
for round in 1 2; do python -m rlvr.probes "$run" "$round"; done
echo "Final adapter in $run/round2/policy.gguf"
