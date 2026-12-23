"""Recount the release data and independently check the clipped policy objective."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parent


def read_csv(name):
    with (ROOT / "docs" / (name + ".csv")).open(newline="") as f:
        return list(csv.DictReader(f))


def paired(a, b):
    gained = len(a - b)
    lost = len(b - a)
    n = gained + lost
    p = min(1, 2 * sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n)
    return gained, lost, p


def scores():
    table = read_csv("comparison")
    assert len(table) == len({(t["suite"], t["task"]) for t in table}) == 234
    expected = {
        "poly": [(3, 6), (3, 5), (7, 10), (6, 9)],
        "bevy": [(20, 26), (22, 31), (19, 30), (20, 29)],
        "rust": [(127, 141), (127, 139), (128, 139), (128, 146)],
    }
    attempts = 0
    for suite, n in [("poly", 30), ("bevy", 48), ("rust", 156)]:
        tasks = [t for t in table if t["suite"] == suite]
        assert len(tasks) == n
        wins = {}
        for i, m in enumerate(("q2", "grpo", "q4", "q8")):
            first = {t["task"] for t in tasks if t[m + "_first"] == "pass"}
            final = {t["task"] for t in tasks if t[m + "_final"] == "pass"}
            wins[m] = final
            assert first <= final and (len(first), len(final)) == expected[suite][i]
            if suite == "bevy":
                assert sum(t[m + "_raw"] == "pass" for t in tasks) == [14, 15, 9, 14][i]
            attempts += 2 * n - len(first)
            print(
                suite,
                m,
                len(first),
                "->",
                len(final),
                "tokens",
                sum(int(t[m + "_tokens"]) for t in tasks),
            )
        for ref in ("q2", "q4", "q8"):
            g, l, p = paired(wins["grpo"], wins[ref])
            print(f"  zweck vs {ref}  +{g} -{l}  p={p:.4f}")
    assert attempts == 1262
    follow = read_csv("repairs")
    chosen = {
        t["task"] for t in table if t["suite"] == "rust" and t["q2_first"] != "pass"
    }
    assert len(follow) == len(chosen) == 29 and {t["task"] for t in follow} == chosen
    a, b = ({t["task"] for t in follow if t[m] == "pass"} for m in ("grpo", "q8"))
    assert (len(a), len(b), len(a & b)) == (16, 17, 14)
    print(attempts, "main submissions and", len(follow) * 2, "shared-draft repairs")


def training():
    data = read_csv("rewards")
    assert len(data) == len({row["seed"] for row in data}) == 224
    groups = defaultdict(list)
    for row in data:
        groups[row["id"]].append(row)
        assert (
            int(row["reward"])
            == int(row["status"] == "pass")
            == int(bool(row["extra"]))
        )
    assert len(groups) == 56 and all(len(g) == 4 for g in groups.values())
    assert sum(int(t["reward"]) for t in data) == 92
    assert sorted(t["id"] for t in data if t["extra"] == "test_failure") == [
        "boost",
        "camera",
        "hud",
    ]
    mixed = {k for k, v in groups.items() if len({x["reward"] for x in v}) == 2}
    evidence = ROOT / "evidence"
    steps = [
        json.loads(line)
        for line in (evidence / "updates.jsonl").read_text().splitlines()
    ]
    assert {s["id"] for s in steps} == mixed and len(mixed) == len(steps) == 23
    metrics = json.loads((evidence / "training.json").read_text())
    assert len(metrics) == 2
    tokens = [0, 0]
    clips = [0, 0]
    for idx, s in enumerate(steps, 1):
        assert s["step"] == idx and 0 < s["grad_norm"] < math.inf
        rows = groups[s["id"]]
        rewards = [int(x["reward"]) for x in rows]
        r = int(idx > 14)
        for x, z in zip(rows, s["records"], strict=True):
            assert int(x["round"]) == r + 1 and z["seed"] == int(x["seed"])
            assert z["reward"] == int(x["reward"])
            adv = (z["reward"] - mean(rewards)) / pstdev(rewards)
            assert (
                abs(z["advantage"] - adv) < 1e-12
                and abs(float(x["advantage"]) - adv) < 1e-12
            )
            ratios = [
                math.exp(c - o) for c, o in zip(z["current"], z["old"], strict=True)
            ]
            assert len(ratios) == z["tokens"] == int(x["tokens"])
            terms = [min(adv * v, adv * max(0.8, min(1.2, v))) for v in ratios]
            hits = sum(v > 1.2 if adv > 0 else v < 0.8 for v in ratios)
            assert abs(-mean(terms) - z["loss"]) < 2e-6 and hits == z["clipped"]
            tokens[r] += len(ratios)
            clips[r] += hits
    assert tokens == [m["tokens"] for m in metrics] == [6917, 4758]
    assert clips == [m["clipped"] for m in metrics] == [113, 71]
    print(len(mixed), "updates,", sum(tokens), "tokens,", sum(clips), "clipped")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    scores()
    training()
