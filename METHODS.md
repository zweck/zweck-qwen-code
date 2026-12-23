# How we trained and evaluated zweck Rust v0.1

[Results](README.md) · [Reproduction guide](TRAINING.md) · [Browse the tasks](https://zweck.github.io/zweck-qwen-code/benchmarks.html)

## The training run

The frozen base was [Qwen4-35B-A3B UD-IQ2_XXS](model.json). A new rank-16 LoRA with alpha 16 and zero dropout targeted the query, key, value and output projections of full attention and the QKV, gate and output projections of linear attention. In total, 260 float32 tensors contained 14,254,080 trainable parameters. The trainer used packed GGUF weights in Unsloth, gradient checkpointing, bfloat16 autocast, a 1,024-token training limit and host offload. Only the LoRA parameters received updates.

The project generated 32 headless [Bevy ECS systems](src/train.rs) with randomized type names and 24 [Rust functions](rlvr/tasks.py) on signed integer slices. Each round sampled a fresh 16 systems and 12 functions. The chat template disabled thinking. Reference answers and tests were used only by the scorer. They were absent from the model inputs. Every reference passed and empty and syntactically invalid controls failed. The tasks are narrow and share programming patterns.

For each prompt, llama.cpp sampled four responses at temperature 0.85 with no other sampling filters and a 320-token limit. Each seed was 3407 + 1000 × round + 4 × problem index + sample index, using rounds 1 and 2 and zero-based indices. The first round used the base. The second used the exported first adapter at scale 1 and resumed the same LoRA and AdamW states. Generation and optimization ran in separate processes.

Sandboxed Rust compilation and behavioral tests gave a reward of one on success and zero otherwise. The scorer allowed one enclosing Rust fence. The trainer kept the original response tokens, including fences and a sampled end marker. A rendering mismatch interrupted sampling after 13 groups. The updated sampler retained the verified groups and restarted the incomplete group with the same seeds. Three saved responses decoded differently from the server text. All three failed compilation under both renderings.

## Policy update

We adapted the [clipped GRPO objective in DeepSeekMath](https://arxiv.org/abs/2402.03300) with reference KL weight zero. For each group with both reward values, subtract the mean and divide by the population standard deviation to get each response advantage A. For each sampled response token, let r be the exponential of the current log probability minus the old log probability, using the same temperature. Compute the smaller of r × A and clamp(r, 0.8, 1.2) × A. Negate and average over tokens within each answer, then average the four answers equally. Prompt tokens contribute no loss. Each group takes one AdamW step at 0.00003 learning rate, zero weight decay and gradient norm cap 1. Shuffle the mixed groups once per round with seed 3407 + round.

| Measure | Round 1 | Round 2 |
|---|---:|---:|
| Attempts rewarded | 43/112 | 49/112 |
| Groups with an update | 14/28 | 9/28 |
| Tokens contributing to loss | 6,917 | 4,758 |
| Clipped tokens | 113 | 71 |
| Peak PyTorch allocation | 13.44 GiB | 13.95 GiB |
| Peak PyTorch reservation | 13.91 GiB | 14.45 GiB |

PyTorch memory numbers cover optimization only. Inference, driver memory and host RAM are separate. Each round saw different tasks, so the reward counts cannot measure progress.

The trainer recomputed the old token log probabilities before the first update in each round. These approximate the sampler probabilities because llama.cpp and the trainer use different kernels. Even repeated training-mode scoring before any step clipped 8 of 729 tokens in round one and 4 of 252 in round two. A successful numerical audit confirms the calculation given the logged probabilities. It does not eliminate this discrepancy.

Only 23 groups contributed to optimization. All four attempts failed on 20 Bevy problems and two slice problems. All four passed on the other 11 uniform groups. Three of 92 rewarded answers failed [post-hoc checks](rlvr/probes.py) for repeated boost, mismatched HUD queries and a camera at an extreme coordinate. Their original positive updates remain in the model. The [reward table](docs/rewards.csv) uses an empty extra field for attempts that earned zero. Only the 92 attempts in mixed groups enter the [update records](evidence/updates.jsonl). The overlap with the total count of rewarded attempts is a coincidence. Of the 92 attempts used, 48 passed and 44 failed.

## Controlled evaluation

The primary comparison was total Polyglot Rust libraries solved after at most one diagnostic retry, zweck versus 8-bit. The Bevy and HumanEval suites were secondary. The base comparisons used the same tokenizer, [llama.cpp source](https://github.com/ggml-org/llama.cpp/tree/a4e5552dbbb8128d5a3335b7dafba40a45a24eac), initial token sequences and ordered batches, with greedy generation, seed 3407, thinking disabled, repetition penalty 1, no prompt cache and no speculation. The four deployments used [the original 2-bit base](model.json) or [the pinned 4-bit and 8-bit bases](evidence/other-bases.json). Only zweck applied the LoRA. The 8-bit run used CPU and GPU placement with repacking disabled. The base revisions, quantization recipes and placement differ. This compares those deployments as a whole.

| Suite | Per-slot context | Output per attempt | Pass requirement |
|---|---:|---:|---|
| [30 Polyglot Rust libraries](https://github.com/Aider-AI/polyglot-benchmark/tree/7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f/rust/exercises/practice) | 8,192 | 2,048 | Replace src/lib.rs and pass offline Cargo tests, including ignored tests |
| 48 project Bevy ECS systems | 2,048 | 512 | A tick system passes the primary game state and a second hidden state |
| [156 MultiPL-E HumanEval Rust tasks](https://huggingface.co/datasets/nuprl/MultiPL-E/tree/28441b6024e71d4a1c1c0f6bf171c935cd5a43f2/humaneval-rs) | 2,048 | 512 | Complete the supplied Rust function signature and pass the test harness |

Each server had four slots. Bevy first attempts were submitted singly. All other batches used up to four prompts. No reference solution or hidden test appeared in an initial prompt. All 56 training prompt token arrays were distinct from the evaluation prompts. The public tasks may have appeared in pretraining and the benchmarks had been used in earlier experiments.

Polyglot and Bevy allowed one enclosing Markdown fence. Bevy raw scores appear separately. HumanEval stopped at the closing brace supplied by the harness. Each primary failure received one retry with the model’s own draft and up to 1,800 diagnostic characters. Capped responses were retained. Passing first answers stood. Bevy’s second check never supplied feedback and confirmed all 116 passing submissions. Isolated runs reproduced the recorded statuses of all 1,262 main submissions and 58 follow-up answers.

The [CSV](docs/comparison.csv) reports raw status for Bevy, first status after any allowed cleanup, final status and total output tokens across both attempts. q2, grpo, q4 and q8 identify the respective deployments. The two-sided exact sign test uses only tasks with different pass outcomes. No multiple-comparison adjustment was applied.

| After feedback vs 8-bit | Both passed | Only zweck | Only 8-bit | Neither | Paired p |
|---|---:|---:|---:|---:|---:|
| Polyglot | 3 | 2 | 6 | 19 | 0.289 |
| Bevy | 25 | 6 | 4 | 13 | 0.754 |
| HumanEval | 136 | 3 | 10 | 7 | 0.092 |

Small samples and these p-values cannot establish equivalence. A prior Bevy check reordered retries with fixed drafts and reduced zweck’s total from 31 to 29, while the 2-bit base stayed at 26. Each repaired seven out of 28 drafts when given identical inputs, with six shared successes. The new HumanEval follow-up gave both zweck and the 8-bit base all 29 failed drafts from the fresh 2-bit base, with identical diagnostics, token arrays and batching. They made 16 and 17 repairs respectively, sharing 14. These selected subsets add no new benchmark tasks.
