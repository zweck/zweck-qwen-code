# zweck-qwen-code

**One shared Qwen4 base and a LoRA for each supported programming language.** Choose a language at startup and connect to the same local model name, `zweck-qwen-code`.

[Download the v0.1 package](https://github.com/zweck/zweck-qwen-code/releases/download/v0.1/zweck-qwen-code-v0.1.zip) · [Project site](https://zweck.github.io/zweck-qwen-code/) · [Quick start](QUICKSTART.md)

The ZIP includes the launcher and all released adapters. First setup downloads the two pinned base shards once from Hugging Face. Each language adapter is also available independently. Use the same base directory across releases.

| Language | Version | In this repository | Hugging Face |
|---|---|---|---|
| Rust | v0.1 | [GGUF · 80.6 MB](adapters/rust/zweck-rust-grpo.gguf) | [pjhauser/zweck-rust](https://huggingface.co/pjhauser/zweck-rust) |

With Python 3.11 or newer and a compatible llama-server on PATH, run these commands after extracting the ZIP or cloning the repository.

```sh
python3 zweck.py download rust
python3 zweck.py serve rust
```

## How close can a 2-bit model get to 8-bit coding performance?

**[zweck Rust v0.1](https://huggingface.co/pjhauser/zweck-rust)** is the first experiment. It adds an 80.6 MB GGUF LoRA to Qwen4-35B-A3B UD-IQ2_XXS. A single RTX 3090 handled 23 GRPO updates using Rust compiler and behavior tests as rewards. The name *zweck* comes from the German word for purpose.

[Explore the benchmarks](https://zweck.github.io/zweck-qwen-code/benchmarks.html) · [Read the research post](https://zweck.github.io/zweck-qwen-code/experiment.html) · [Methods and limitations](METHODS.md) · [Train an adapter](TRAINING.md)

## The result depends on the task

The adapter solved five of 30 complete Rust libraries after feedback, compared with six for the same base and nine for the 8-bit model. On Bevy game systems the adapter gained eight tasks over its base and lost three. The lead shrank when we changed the order of retries. **Treat this as an experimental checkpoint.** The results do not establish a general improvement in Rust or equivalence to 8-bit Qwen.

| Deployment | Polyglot Rust /30 | Bevy ECS /48 | HumanEval Rust /156 | On disk |
|---|---:|---:|---:|---:|
| 2-bit base | 3 → 6 | 20 → 26 | 127 → 141 | 23.40 GB |
| **zweck Rust v0.1** | **3 → 5** | **22 → 31** | **127 → 139** | **23.48 GB** |
| 4-bit base | 7 → 10 | 19 → 30 | 128 → 139 | 34.18 GB |
| 8-bit base | 6 → 9 | 20 → 29 | 128 → 146 | 62.29 GB |

First passes → total solved with at most one diagnostic retry. Polyglot was the primary test. On Polyglot and Bevy, the scorer allowed one outer Markdown fence. The adapter passed 15 Bevy tasks exactly as submitted. All four models used the same initial prompts and generation limits. Sizes include the base and any active adapter in decimal units.

## Use the Hugging Face adapter independently

Use a build with `qwen4exp` and fused LoRA support. The [llama.cpp source used for this experiment](https://github.com/ggml-org/llama.cpp/tree/a4e5552dbbb8128d5a3335b7dafba40a45a24eac) is a reference point. In a separate empty directory, use the Hugging Face CLI to fetch both base shards and the single adapter. Allow about 23.5 GB of disk space. GPU and host memory requirements depend on placement and context length.

```bash
set -e
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --revision 85a51187d937d87d799be9a10fa30732ee31432c \
  --include 'UD-IQ2_XXS/*.gguf' --local-dir .
hf download pjhauser/zweck-rust zweck-rust-grpo.gguf SHA256SUMS \
  --revision v0.1 --local-dir .
sha256sum -c SHA256SUMS
llama-server -m UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf \
  --lora zweck-rust-grpo.gguf --reasoning off --cache-ram 0 \
  -c 2048 -np 1 --host 127.0.0.1 --port 8080
```

The loader finds the second shard beside the first. Apply the adapter once at the default scale of 1.0. Its internal GGUF name is `Bevy policy`. The example uses one slot for generation. In a second terminal, try a short Rust function.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Implement fn first_repeat(xs: &[i32]) -> Option<i32> in Rust. Return the first value encountered twice, or None. Return code only."}],"temperature":0,"max_tokens":512}'
```

Review generated code before use. Run tests in a disposable isolated environment without network access, secrets or writable host directories.

## Audit the numbers

Run these commands from the repository root with Python 3.11 or later. The verifier needs only the standard library. Open the local URL to explore the charts.

```sh
python3 verify.py
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

- [Task outcomes](docs/comparison.csv) cover 234 problems, four deployments and 1,262 submissions. [Identical-draft repairs](docs/repairs.csv) cover a separate 58 submissions.
- [Rewards](docs/rewards.csv) cover all 224 training answers, including three false positives exposed by additional checks.
- [Token scores](evidence/updates.jsonl) let you independently reconstruct the 23 clipped updates without a GPU. [Training metrics](evidence/training.json) include peak memory and versions.
- [Training implementation](rlvr/learn.py), [rollout generation](rlvr/rollout.py), [task generator](rlvr/tasks.py) and [extra checks](rlvr/probes.py) implement the two-round experiment. See [TRAINING.md](TRAINING.md) for the environment, isolation requirements and export steps.

Only outcomes and numerical evidence are included for evaluation. The verifier checks arithmetic and consistency. Recompiling the 1,320 evaluated submissions requires the underlying programs, which are outside this release.

## License and attribution

[Apache License 2.0](LICENSE) · [NOTICE](NOTICE). This is an independent adaptation of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) using [Unsloth’s quantized base](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). The base shards, third-party benchmark contents and dependencies are available separately under their respective terms.
