"""Clipped outcome GRPO, microbatch of one completion, no separate KL term."""

import importlib.metadata
import json
import math
import os
import random
import sys
import time
from pathlib import Path

from .common import BASE, MANIFEST, RANK, SEED, TARGETS, digest, rows, save, verify_base

LR = 3e-5
CLIP = 0.2


def advantages(rewards):
    assert len(rewards) == 4 and set(rewards) <= {0, 1}
    mean = sum(rewards) / len(rewards)
    sd = math.sqrt(mean * (1 - mean))
    return [(r - mean) / sd if sd else 0.0 for r in rewards]


def objective(current, old, adv):
    import torch

    ratio = (current - old.detach()).exp()
    raw = adv * ratio
    bounded = adv * ratio.clamp(1 - CLIP, 1 + CLIP)
    return -torch.minimum(raw, bounded).mean(), (raw > bounded).sum().item()


def logps(model, prompt, ids, temp):
    import torch

    # Last prompt token predicts the first sampled token. EOS also gets a loss.
    x = torch.tensor([prompt + ids], dtype=torch.long, device="cuda")
    n = len(ids)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=x[:, :-1], logits_to_keep=n, use_cache=False).logits
    assert logits.size(0) == 1 and logits.size(1) >= n
    pred = logits[0, -n:, :].float() / temp
    return -torch.nn.functional.cross_entropy(pred, x[0, -n:], reduction="none")


def train(d, r):
    assert __debug__ and r in (1, 2)
    start = time.monotonic()
    out = d / f"round{r}"
    dest = out / "result"
    path = out / "groups.jsonl"
    assert f"Replay matched {r} 112 {digest(path)}" in (out / "replay.log").read_text()
    verify_base()
    dest.mkdir()
    os.chdir(dest)
    os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
    # Unsloth installs patches before PEFT imports.
    from unsloth import FastLanguageModel  # isort: skip

    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    from .rollout import TEMP

    base = BASE
    manifest = MANIFEST
    all_groups = rows(path)
    assert len(all_groups) == 28
    groups = [g for g in all_groups if len({s["reward"] for s in g["samples"]}) == 2]
    assert groups
    random.Random(SEED + r).shuffle(groups)
    print("Training on", len(groups), "mixed groups of 4, from", len(all_groups))
    model, _tok = FastLanguageModel.from_pretrained(
        model_name=str(base),
        gguf_file=min(manifest["files"]),
        gguf_packed=True,
        offload_layers="auto",
        max_seq_length=1024,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        target_modules=TARGETS,
        r=RANK,
        lora_alpha=RANK,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )
    model.train()
    named = {k: v for k, v in model.named_parameters() if v.requires_grad}
    params = list(named.values())
    count = sum(p.numel() for p in params)
    print("Trainable", count, params[0].dtype)
    assert count == 14254080 and len(params) == 260 and all("lora_" in k for k in named)
    assert all(v.dtype == torch.float32 for v in params)
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    inherited = None
    previous = 0
    if r == 2:
        last = d / "round1/result"
        source = last / "adapter/adapter_model.safetensors"
        original = load_file(source)
        set_peft_model_state_dict(model, original)
        current = get_peft_model_state_dict(model)
        assert current.keys() == original.keys() and all(
            torch.equal(current[k].cpu(), v) for k, v in original.items()
        )
        opt.load_state_dict(
            torch.load(last / "optimizer.pt", map_location="cpu", weights_only=True)
        )
        previous = json.loads((last / "metrics.json").read_text())["steps"]
        assert len(opt.state) == len(named) and all(
            v["step"].item() == previous for v in opt.state.values()
        )
        inherited = {
            "adapter": digest(source),
            "optimizer": digest(last / "optimizer.pt"),
            "steps": previous,
        }
        print("Resumed policy and AdamW", inherited)
    else:
        assert all(
            v.count_nonzero().item() == 0 for k, v in named.items() if "lora_B" in k
        )
    old = {}

    def score_answer(g, s):
        return logps(model, g["prompt"], s["ids"], TEMP)

    # Use exactly the same training-mode forward for the denominator. No optimizer
    # step until every old-policy score in this rollout batch has been frozen.
    for i, g in enumerate(groups):
        for s in g["samples"]:
            p = score_answer(g, s).detach()
            assert p.shape == (len(s["ids"]),) and torch.isfinite(p).all()
            old[s["seed"]] = p
        if i % 4 == 0:
            print(
                "Scored old policy",
                i + 1,
                "/",
                len(groups),
                "last mean logp",
                float(p.mean()),
            )
    assert len(old) == 4 * len(groups)
    save(dest / "old.json", {str(k): v.tolist() for k, v in old.items()})
    logs = []
    with (dest / "steps.jsonl").open("x") as stream:
        for i, g in enumerate(groups):
            opt.zero_grad(set_to_none=True)
            rewards = [s["reward"] for s in g["samples"]]
            adv = advantages(rewards)
            records = []
            for s, a in zip(g["samples"], adv, strict=True):
                before = old[s["seed"]]
                now = score_answer(g, s)
                loss, nclip = objective(now, before, a)
                assert torch.isfinite(loss)
                (loss / 4).backward()
                shift = now.detach() - before
                records.append(
                    {
                        "seed": s["seed"],
                        "reward": s["reward"],
                        "advantage": a,
                        "tokens": len(before),
                        "loss": loss.item(),
                        "clipped": nclip,
                        "mean_abs_logratio": shift.abs().mean().item(),
                        "max_abs_logratio": shift.abs().max().item(),
                        "current": now.detach().tolist(),
                    }
                )
            assert all(p.grad is not None for p in params)
            norm = torch.nn.utils.clip_grad_norm_(
                params, 1.0, error_if_nonfinite=True
            ).item()
            assert norm > 0
            opt.step()
            step = {
                "id": g["id"],
                "suite": g["suite"],
                "step": i + 1 + previous,
                "grad_norm": norm,
                "records": records,
            }
            logs.append(step)
            stream.write(json.dumps(step, allow_nan=False) + "\n")
            stream.flush()
            print(
                "Step",
                step["step"],
                g["id"],
                "wins",
                sum(rewards),
                "grad",
                round(norm, 6),
                "clipped",
                sum(z["clipped"] for z in records),
                "of",
                sum(z["tokens"] for z in records),
                "max |log ratio|",
                max(z["max_abs_logratio"] for z in records),
            )
    assert all(x["step"].item() == len(groups) + previous for x in opt.state.values())
    assert all(torch.isfinite(p).all() for p in params)
    model.save_pretrained(dest / "adapter")
    torch.save(opt.state_dict(), dest / "optimizer.pt")
    records = [record for step in logs for record in step["records"]]
    report = {
        "base": manifest,
        "device": torch.cuda.get_device_name(0),
        "seed": SEED,
        "round": r,
        "trainable": count,
        "rank": RANK,
        "alpha": RANK,
        "targets": TARGETS,
        "lr": LR,
        "clip": CLIP,
        "beta": 0,
        "temperature": TEMP,
        "group_size": 4,
        "groups": len(all_groups),
        "steps": len(groups),
        "inherited": inherited,
        "total_steps": previous + len(groups),
        "tokens": sum(z["tokens"] for z in records),
        "clipped": sum(z["clipped"] for z in records),
        "responses": digest(path),
        "train_script": digest(Path(__file__)),
        "adapter": digest(dest / "adapter/adapter_model.safetensors"),
        "elapsed_seconds": time.monotonic() - start,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "versions": {
            p: importlib.metadata.version(p)
            for p in ("torch", "unsloth", "peft", "gguf", "transformers")
        },
    }
    save(dest / "metrics.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    train(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
