# zweck-qwen-code v0.1

The package includes the Rust LoRA and a Python launcher for one shared Qwen4 base. Use Python 3.11 or later, a filesystem that supports hard links and files larger than 12 GB, and a [llama-server build supporting qwen4exp and fused LoRA](https://github.com/ggml-org/llama.cpp/tree/a4e5552dbbb8128d5a3335b7dafba40a45a24eac). Put the executable on PATH or set LLAMA_SERVER to its absolute path. Plan for 23.5 GB of model files plus working space. Disk size does not predict memory use.

In the extracted directory, run the following commands.

```sh
python3 zweck.py download rust
python3 zweck.py serve rust
```

The first command fetches two pinned shards from Unsloth on Hugging Face. Rerun it after an interruption to resume. It checks SHA-256 digests before accepting each shard. If verification fails, inspect the file named in the error and move it aside before retrying. Run one downloader at a time.

Already have this exact base? Point the launcher at the folder containing UD-IQ2_XXS. The verify and serve commands do not download weights.

```sh
python3 zweck.py verify rust --base-dir /path/to/base
python3 zweck.py serve rust --base-dir /path/to/base
```

The server listens on loopback at port 8080. Pass --port 8081 if the default port is in use. In a separate terminal, try a short function.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"zweck-qwen-code","messages":[{"role":"user","content":"Implement fn first_repeat(xs: &[i32]) -> Option<i32> in Rust. Return the first value encountered twice, or None. Return code only."}],"temperature":0,"max_tokens":512}'
```

Select one language at startup. The v0.1 registry contains Rust only. The launcher uses scale 1, thinking off and a 2,048-token context. Stop the server with Ctrl+C. Keep the unauthenticated local endpoint private. Review generated code and use a disposable offline environment for testing.

[Model card](https://huggingface.co/pjhauser/zweck-rust) · [Results](https://zweck.github.io/zweck-qwen-code/benchmarks.html) · [Source](https://github.com/zweck/zweck-qwen-code)

This experimental release improved some Bevy outcomes and regressed on complete Rust libraries. See LICENSE and NOTICE for attribution and terms.
