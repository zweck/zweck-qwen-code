"""Check the adapter export against all 40 source layers, including packed gates."""

import json
import sys
from pathlib import Path

import gguf
import numpy as np
from safetensors import safe_open


def audit(result, path):
    report = json.loads((result / "metrics.json").read_text())
    perm = np.arange(4096).reshape(16, 2, 128).transpose(1, 0, 2).reshape(-1)
    g = gguf.GGUFReader(path)
    assert (
        g.fields["adapter.lora.alpha"].contents()
        == report["alpha"]
        == report["rank"]
        == 16
    )
    gt = {t.name: t.data for t in g.tensors}
    assert len(gt) == 200
    with safe_open(
        result / "adapter/adapter_model.safetensors", framework="numpy"
    ) as w:
        keys = w.keys()
        assert len(keys) == 260
        assert all(
            np.isfinite(w.get_tensor(k)).all() and np.any(w.get_tensor(k)) for k in keys
        )
        for i in range(40):

            def get(module, kind, i=i):
                return w.get_tensor(
                    f"base_model.model.model.layers.{i}.{module}.lora_{kind}.weight"
                )

            def stored(module, kind, i=i):
                return gt.pop(f"blk.{i}.{module}.weight.lora_{kind.lower()}")

            if i % 4 == 3:
                for target, gg in [("q", "q"), ("k", "k"), ("v", "v"), ("o", "output")]:
                    for typ in "AB":
                        np.testing.assert_array_equal(
                            get("self_attn." + target + "_proj", typ),
                            stored("attn_" + gg, typ),
                        )
            else:
                a = stored("attn_qkv_gate", "A")
                b = stored("attn_qkv_gate", "B") * (16 / 32)
                assert not b[8192:, :16].any() and not b[:8192, 16:].any()
                np.testing.assert_array_equal(
                    a[:16], get("linear_attn.in_proj_qkv", "A")
                )
                np.testing.assert_array_equal(a[16:], get("linear_attn.in_proj_z", "A"))
                np.testing.assert_array_equal(
                    b[:8192, :16],
                    get("linear_attn.in_proj_qkv", "B")[
                        np.r_[np.arange(4096), 4096 + perm]
                    ],
                )
                np.testing.assert_array_equal(
                    b[8192:, 16:], get("linear_attn.in_proj_z", "B")[perm]
                )
                np.testing.assert_array_equal(
                    stored("ssm_out", "A"), get("linear_attn.out_proj", "A")[:, perm]
                )
                np.testing.assert_array_equal(
                    stored("ssm_out", "B"), get("linear_attn.out_proj", "B")
                )
    assert not gt
    print(
        path.name,
        "260 nonzero finite tensors, exact F32 mapping across all 40 layers after permutation, fusion and scaling",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
