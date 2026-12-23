"""Paths and shared IO. Require the exact frozen base before GPU work."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("ZWECK_BASE", ROOT / "models/base")).resolve()
MANIFEST = json.loads((ROOT / "model.json").read_text())["base"]
Q2 = BASE / min(MANIFEST["files"])
BINARY = Path(
    os.environ.get("LLAMA_SERVER", ROOT / "llama.cpp/build/bin/llama-server")
).resolve()
SEED = 3407
RANK = 16
TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_base():
    for name, info in MANIFEST["files"].items():
        path = BASE / name
        if path.stat().st_size != info["size"] or digest(path) != info["sha256"]:
            raise ValueError(f"Base mismatch: {name}")


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def encode(tok, history):
    text = tok.apply_chat_template(
        history, enable_thinking=False, tokenize=False, add_generation_prompt=True
    )
    return tok.encode(text, add_special_tokens=False)
