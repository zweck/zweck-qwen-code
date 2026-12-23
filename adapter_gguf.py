"""Fuse llama.cpp's F32 LoRA export for the packed Qwen4 pilot, preserving alpha/rank."""

import argparse
from pathlib import Path

import gguf
import numpy as np


def convert(src, dest):
    reader = gguf.GGUFReader(src)
    alpha = reader.fields["adapter.lora.alpha"].contents()
    arrays = {t.name: t.data for t in reader.tensors}
    if alpha != 16 or len(arrays) != 260 or dest.exists():
        raise ValueError("Expected rank-16 pilot export and a new destination")
    if not all(a.dtype == np.float32 and np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Expected finite F32 weights")
    result = {}
    for layer in range(40):
        prefix = f"blk.{layer}."
        if layer % 4 == 3:
            continue
        a, b = [arrays.pop(prefix + "attn_qkv.weight.lora_" + k) for k in "ab"]
        c, d = [arrays.pop(prefix + "attn_gate.weight.lora_" + k) for k in "ab"]
        if (a.shape, b.shape, c.shape, d.shape) != (
            (16, 2048),
            (8192, 16),
            (16, 2048),
            (4096, 16),
        ):
            raise ValueError(f"Unexpected projection layout in layer {layer}")
        # llama.cpp applies alpha / rank per projection. The fused rank doubles,
        # so double only these B blocks. Keep the global alpha and other layers intact.
        stacked = np.concatenate([a, c])
        blocks = np.zeros((12288, 32), dtype=np.float32)
        blocks[:8192, :16] = 2 * b
        blocks[8192:, 16:] = 2 * d
        result[prefix + "attn_qkv_gate.weight.lora_a"] = stacked
        result[prefix + "attn_qkv_gate.weight.lora_b"] = blocks
    result.update(arrays)
    writer = gguf.GGUFWriter(dest, arch="qwen4exp")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, alpha)
    writer.add_name("Bevy " + dest.stem)
    for name, array in result.items():
        writer.add_tensor(name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    saved = gguf.GGUFReader(dest)
    if (
        len(saved.tensors) != 200
        or saved.fields["adapter.lora.alpha"].contents() != alpha
    ):
        raise ValueError("Bad GGUF adapter")
    for t in saved.tensors:
        np.testing.assert_array_equal(t.data, result.pop(t.name))
    print(f"Checked all {len(saved.tensors)} saved tensors in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    convert(args.src, args.dest)
