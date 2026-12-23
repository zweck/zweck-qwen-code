# Reproduce the Rust training procedure

The v0.1 recipe samples 224 answers and takes one update per group that contains both passes and failures. A new run can produce different answers and a different update count. [verify.py](verify.py) checks the recorded run without a GPU or any generated code.

## Environment

Use a disposable Linux machine with a dedicated CUDA GPU, sufficient host RAM for offload, Python 3.12, Cargo, Bubblewrap, util-linux, a C++ toolchain and CMake. The reference machine used an RTX 3090, CUDA 13.0, Python 3.12.13 and Arch Linux system Rust 1.100.1. The [version list](requirements.txt) records its Python packages. Install the Hugging Face CLI separately for setup.

**The scorer compiles and runs untrusted code.** Use a disposable VM with no credentials, valuable data or sensitive mounts. After fetching dependencies, disconnect it from the network. The scorer uses Linux namespaces, a private temporary filesystem, read-only dependency mounts, CPU, file and address space limits, and a wall timeout. These controls assume working user namespaces and a system rustc under /usr/bin. A rustup-only installation in a home directory is invisible inside the sandbox. Do not disable isolation to resolve a build failure.

From the repository root, in a fresh environment with uv installed, prepare the toolchain. Install llama.cpp outside this repository. The referenced revision matches the tracked source files used for the experiment.

```bash
set -e
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip check
cargo fetch --locked
export LLAMA_CPP="$PWD/../llama.cpp-zweck"
git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_CPP"
git -C "$LLAMA_CPP" checkout --detach a4e5552dbbb8128d5a3335b7dafba40a45a24eac
cmake -S "$LLAMA_CPP" -B "$LLAMA_CPP/build" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$LLAMA_CPP/build" --target llama-server -j4
```

## Prepare model inputs

Use a new models directory. The packed base and the conversion config have separate directories. If you already have the pinned GGUF shards you can reuse them by placing both under models/base/UD-IQ2_XXS and skipping the first download.

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 85a51187d937d87d799be9a10fa30732ee31432c \
  --include 'UD-IQ2_XXS/*.gguf' --local-dir models/base
hf download Qwen/Qwen4-35B-A3B \
  --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 \
  config.json tokenizer-compat/tokenizer.json tokenizer-compat/chat_template.jinja \
  tokenizer_config.json generation_config.json preprocessor_config.json \
  video_preprocessor_config.json --local-dir models/config
cp models/config/tokenizer-compat/{tokenizer.json,chat_template.jinja} models/base/
cp models/config/{tokenizer_config,generation_config,preprocessor_config,video_preprocessor_config}.json models/base/
cp models/base/tokenizer.json models/config/
python -c 'from rlvr.common import verify_base; verify_base()'
```

The archived chat template also accepted aliases for reasoning effort. With thinking off, the public template produces identical IDs for all 56 training prompts. The launcher accepts absolute paths through ZWECK_BASE, QWEN_CONFIG and LLAMA_SERVER to override the defaults.

## Check and train

Keep Python assertions enabled. Run these checks after isolating the machine. Only the last command starts the GPU experiment.

```bash
cargo test --offline --locked
CUDA_VISIBLE_DEVICES="" python -m unittest -v rlvr.test_learn
python verify.py
./train.sh
```

1. The launcher creates a fresh directory under runs and checks the references and negative controls. [rollout.py](rlvr/rollout.py) samples with a local Unix socket and four slots, then [score.py](rlvr/score.py) grades decoded tokens. A second pass must reproduce all outcomes before learning starts.
2. [learn.py](rlvr/learn.py) computes old log probabilities, trains only mixed groups and saves the LoRA and AdamW state. The llama.cpp converter writes split F32 weights. [adapter_gguf.py](adapter_gguf.py) combines QKV and gate projections. In those layers the fused rank doubles to 32, so the two B blocks are doubled to preserve the alpha/rank scaling. [check_export.py](rlvr/check_export.py) compares the 200 exported tensors with 260 source tensors across 40 layers.
3. The second round samples with the first adapter, then resumes its optimizer and weights. The complete cumulative LoRA is in round2/policy.gguf. Apply this single file at scale 1.0. The later probe checks leave all updates intact.

This portable package removes workstation scheduling, earlier experiment directories and the inactive scale-zero adapter from the first sampling stage. The archived run used those conveniences. The packaged controls, scoring replay, token alignment, objective tests and export checks were verified against the saved run. Both exports were reproduced byte for byte. The portable launcher has not been used to retrain the entire model. Kernel choice, concurrency and floating-point variation can affect generations even with fixed seeds. See [METHODS.md](METHODS.md) for quantitative limits.
