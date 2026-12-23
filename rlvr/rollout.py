"""Sample current policy on a Unix socket. Preserve the sampled IDs including EOS."""

import json
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import httpx

from .common import BINARY, Q2, ROOT, digest, encode, rows, save, verify_base
from .score import dependencies
from .tasks import bank, grade, messages

TEMP = 0.85
CAP = 320
OPTIONS = {
    "n_predict": CAP,
    "temperature": TEMP,
    "samplers": ["temperature"],
    "repeat_penalty": 1.0,
    "cache_prompt": False,
    "stream": False,
    "return_tokens": True,
}


@contextmanager
def serve(out, adapters):
    with tempfile.TemporaryDirectory() as tmp, (out / "server.log").open("ab") as log:
        sock = tmp + "/bench.sock"
        cmd = [
            str(BINARY),
            "--host",
            sock,
            "--no-webui",
            "-m",
            str(Q2),
            "-ngl",
            "99",
            "-c",
            "8192",
            "-np",
            "4",
            "--cache-ram",
            "0",
        ]
        if adapters:
            cmd += ["--lora", ",".join(map(str, adapters)), "--lora-init-without-apply"]
        print(cmd)
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            with httpx.Client(
                transport=httpx.HTTPTransport(uds=sock),
                base_url="http://localhost",
                timeout=360,
                trust_env=False,
            ) as client:
                for _ in range(600):
                    if proc.poll() is not None:
                        raise RuntimeError("Model startup failed")
                    try:
                        if client.get("/health").is_success:
                            break
                    except httpx.ConnectError:
                        pass
                    time.sleep(0.5)
                else:
                    raise TimeoutError("Model startup")
                loaded = client.get("/lora-adapters").raise_for_status().json()
                assert {x["id"]: x["path"] for x in loaded} == dict(
                    enumerate(map(str, adapters))
                )
                yield client
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def verify(tok, t, g, r, i):
    prompt = encode(tok, messages(t))
    assert g["prompt"] == prompt and g["id"] == t.name and g["round"] == r
    assert g["suite"] == ("bevy" if t.setup else "rust")
    assert len(g["samples"]) == 4
    for j, s in enumerate(g["samples"]):
        assert s["seed"] == 3407 + r * 1000 + i * 4 + j
        ids = s["ids"]
        assert len(ids) in range(1, CAP + 1) and len(ids) + len(prompt) < 1024
        assert (s["stop"] == "eos" and ids[-1] in (248044, 248046)) or (
            s["stop"] == "limit" and len(ids) == CAP
        )
        assert (
            tok.decode(
                ids[:-1] if s["stop"] == "eos" else ids,
                clean_up_tokenization_spaces=False,
            )
            == s["code"]
        )
        assert s["reward"] == int(s["status"] == "pass")


def run(d, r, replay=False):
    from transformers import PreTrainedTokenizerFast

    assert __debug__ and r in (1, 2)
    tok = PreTrainedTokenizerFast.from_pretrained(
        Q2.parent.parent, local_files_only=True
    )
    out = d / f"round{r}"
    out.mkdir(exist_ok=True)
    tasks = list(bank())[r - 1]
    assert json.loads((d / "controls.json").read_text()) == [
        {"id": t.name, "outcomes": ["pass", "test_failure", "compile_error"]}
        for t in [task for group in bank() for task in group]
    ]
    deps = dependencies()
    path = out / "groups.jsonl"
    if not replay:
        verify_base()
        adapters = [] if r == 1 else [d / "round1/policy.gguf"]
        if r == 2:
            assert "exact F32 mapping" in (d / "round1/audit.log").read_text()
        scales = [] if r == 1 else [{"id": 0, "scale": 1.0}]
        spec = {
            "options": OPTIONS,
            "scales": scales,
            "files": {
                str(p): digest(p)
                for p in [
                    *adapters,
                    BINARY,
                    Path(__file__),
                    ROOT / "rlvr/tasks.py",
                    ROOT / "rlvr/score.py",
                    ROOT / "src/train.rs",
                    ROOT / "model.json",
                ]
            },
        }
        manifest = out / "sampling.json"
        if manifest.exists():
            assert json.loads(manifest.read_text()) == spec
        else:
            save(manifest, spec)
    data = rows(path) if path.exists() else []
    for i, g in enumerate(data):
        verify(tok, tasks[i], g, r, i)
    if replay:
        assert len(data) == len(tasks)
        with ThreadPoolExecutor(4) as pool:
            for g, t in zip(data, tasks, strict=True):
                statuses = list(
                    pool.map(lambda s, t=t: grade(t, s["code"], deps), g["samples"])
                )
                assert statuses == [s["status"] for s in g["samples"]]
        print("Replay matched", r, len(data) * 4, digest(path))
        return
    with (
        serve(out, adapters) as client,
        ThreadPoolExecutor(4) as pool,
        path.open("a") as f,
    ):
        for i in range(len(data), len(tasks)):
            t = tasks[i]
            prompt = encode(tok, messages(t))

            def sample(j, i=i, prompt=prompt):
                seed = 3407 + r * 1000 + i * 4 + j
                res = client.post(
                    "/completion",
                    json=dict(OPTIONS, prompt=prompt, seed=seed, lora=scales),
                )
                if res.is_error:
                    raise RuntimeError(res.text[:800])
                x = res.json()
                cfg = x["generation_settings"]
                if i == 0 and j == 0:
                    print(cfg, x["stop_type"], x["tokens"][-5:])
                assert (
                    cfg["lora"] == scales
                    and cfg["seed"] == seed
                    and abs(cfg["temperature"] - TEMP) < 1e-5
                )
                assert cfg["samplers"] == ["temperature"] and not x["truncated"]
                assert (
                    x["tokens_evaluated"] == len(prompt)
                    and x["timings"]["cache_n"] == 0
                )
                assert x["tokens_predicted"] == len(x["tokens"])
                ids = x["tokens"]
                code = tok.decode(
                    ids[:-1] if x["stop_type"] == "eos" else ids,
                    clean_up_tokenization_spaces=False,
                )
                extra = {}
                if code != x["content"]:
                    extra["rendered"] = x["content"]
                    print(
                        "Token rendering difference",
                        seed,
                        repr(code),
                        repr(x["content"]),
                    )
                return dict(
                    seed=seed,
                    code=code,
                    ids=ids,
                    stop=x["stop_type"],
                    timings=x["timings"],
                    **extra,
                )

            samples = list(pool.map(sample, range(4)))
            for s, status in zip(
                samples,
                pool.map(lambda s, t=t: grade(t, s["code"], deps), samples),
                strict=True,
            ):
                s.update(status=status, reward=int(status == "pass"))
            g = {
                "round": r,
                "id": t.name,
                "suite": "bevy" if t.setup else "rust",
                "prompt": prompt,
                "samples": samples,
            }
            verify(tok, t, g, r, i)
            f.write(json.dumps(g) + "\n")
            f.flush()
            data.append(g)
            counts = [sum(s["reward"] for s in b["samples"]) for b in data]
            print(
                r,
                len(data),
                "/",
                len(tasks),
                t.name,
                counts[-1],
                "of 4 passed. Mixed:",
                sum(0 < n < 4 for n in counts),
                "total passes",
                sum(counts),
            )
    assert len(data) == 28


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), int(sys.argv[2]), "--replay" in sys.argv)
