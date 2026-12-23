"""Training-only tasks, with separate oracles and no benchmark imports."""

import itertools
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .fixtures import Task, tasks
from .score import dependencies, run_rust, score

SYSTEM = (
    "Implement the following function in Rust 2021. Return only Rust code, "
    "without Markdown, a main function or tests."
)


FENCE = re.compile(r"```(?:rust|rs)?[ \t]*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)


# All Rust tasks map a slice of i32 to a Vec<i64>. Intermediate sums fit i64.
def streak(a):
    n = 0
    for x in a:
        n = n + 1 if x > 0 else 0
        yield n


def records(a):
    for i, x in enumerate(a):
        if x not in a[:i]:
            yield x


def streaks(a):
    from itertools import groupby

    return [len(list(g)) for _, g in groupby(a)]


def first_at(a):
    return [next((i for i, y in enumerate(a) if y > x), -1) for x in a]


def spans(a):
    return [
        next((i - j for j in range(i - 1, -1, -1) if a[j] == x), 0)
        for i, x in enumerate(a)
    ]


def lower(a):
    return sorted(a)[(len(a) - 1) // 2]


def blocks(a):
    return [a[i : i + 3] for i in range(0, len(a), 3)]


RULES = [
    (
        "For each item return the distance to its previous equal item, or 0 when there is none.",
        spans,
        "a.iter().enumerate().map(|(i,x)| a[..i].iter().rposition(|v|v==x).map_or(0,|j|(i-j) as i64)).collect()",
    ),
    (
        "Return the absolute difference of each neighboring pair in order.",
        lambda a: [abs(x - y) for x, y in itertools.pairwise(a)],
        "a.windows(2).map(|p|(p[0] as i64 - p[1] as i64).abs()).collect()",
    ),
    (
        "For each prefix of positive length return its lower median (smaller middle for even length).",
        lambda a: [lower(a[: i + 1]) for i in range(len(a))],
        "a.iter().enumerate().map(|(i,_)|{let mut b=a[..=i].to_vec(); b.sort(); b[i/2] as i64}).collect()",
    ),
    (
        "Return distinct values in first occurrence order.",
        records,
        "a.iter().enumerate().filter_map(|(i,&x)|(!a[..i].contains(&x)).then_some(x as i64)).collect()",
    ),
    (
        "Return one sum for each successive block of three values, including a short last block.",
        lambda a: list(map(sum, blocks(a))),
        "a.chunks(3).map(|v|v.iter().map(|&x|x as i64).sum()).collect()",
    ),
    (
        "For each element return the length of the consecutive run of strictly positive values ending there (0 at any nonpositive value).",
        streak,
        "a.iter().scan(0,|n,&x|{*n=if x>0 {*n+1} else {0};Some(*n)}).collect()",
    ),
    (
        "Return indices of strict interior local maxima. Ignore endpoints.",
        lambda a: [i for i in range(1, len(a) - 1) if a[i - 1] < a[i] > a[i + 1]],
        "a.windows(3).enumerate().filter_map(|(i,p)|(p[1]>p[0]&&p[1]>p[2]).then_some((i+1) as i64)).collect()",
    ),
    (
        "For each value return the sum of the other values excluding only the current index.",
        lambda a: [sum(a) - x for x in a],
        "let s:i64=a.iter().map(|&x|x as i64).sum(); a.iter().map(|&x|s-x as i64).collect()",
    ),
    (
        "Return the length of each maximal run of identical adjacent numbers, in order.",
        streaks,
        "a.chunk_by(|x,y|x==y).map(|v|v.len() as i64).collect()",
    ),
    (
        "Order by increasing absolute value, breaking ties by smaller signed value. Preserve duplicates.",
        lambda a: sorted(a, key=lambda x: (abs(x), x)),
        "let mut v:Vec<i64>=a.iter().map(|&x|x as i64).collect(); v.sort_by_key(|&x|(x.abs(),x)); v",
    ),
    (
        "For each element find the first index anywhere in the entire input holding a strictly greater value, or -1 if absent.",
        first_at,
        "a.iter().map(|x|a.iter().position(|y|y>x).map_or(-1,|i|i as i64)).collect()",
    ),
    (
        "Return the maximum minus the minimum in each consecutive overlapping window of three, omitting short windows.",
        lambda a: [max(a[i : i + 3]) - min(a[i : i + 3]) for i in range(len(a) - 2)],
        "a.windows(3).map(|p|*p.iter().max().unwrap() as i64-*p.iter().min().unwrap() as i64).collect()",
    ),
    (
        "For each index return the smallest value strictly to the right, using 0 only for an empty suffix.",
        lambda a: [min(a[i + 1 :], default=0) for i in range(len(a))],
        "a.iter().enumerate().map(|(i,_)|*a[i+1..].iter().min().unwrap_or(&0) as i64).collect()",
    ),
    (
        "Return the values occurring exactly twice, one copy per value in the order of their second appearance.",
        lambda a: [
            x for i, x in enumerate(a) if a.count(x) == 2 and a[:i].count(x) == 1
        ],
        "a.iter().enumerate().filter_map(|(i,&x)|(a[..i].contains(&x)&&a.iter().filter(|&&v|v==x).count()==2).then_some(x as i64)).collect()",
    ),
    (
        "Return the sum of each neighboring pair, in order, including the last with the first. A singleton pairs with itself.",
        lambda a: [x + a[(i + 1) % len(a)] for i, x in enumerate(a)],
        "a.iter().enumerate().map(|(i,&x)|x as i64+a[(i+1)%a.len()] as i64).collect()",
    ),
    (
        "At each index return the count of strictly smaller preceding values, counting repeats.",
        lambda a: [sum(y < x for y in a[:i]) for i, x in enumerate(a)],
        "a.iter().enumerate().map(|(i,x)|a[..i].iter().filter(|&y|y<x).count() as i64).collect()",
    ),
    (
        "Partition stably into negative, zero and positive values in that order.",
        lambda a: sorted(a, key=lambda x: (x > 0) - (x < 0)),
        "let mut v=a.to_vec(); v.sort_by_key(|x|x.signum()); v.into_iter().map(i64::from).collect()",
    ),
    (
        "Return the sums of all nonempty prefixes, with signs alternating starting with plus at position 0.",
        lambda a: [
            sum(x * (-1) ** j for j, x in enumerate(a[: i + 1])) for i in range(len(a))
        ],
        "a.iter().enumerate().scan(0,|s,(i,&x)|{*s+=if i%2==0{x as i64}else{-(x as i64)};Some(*s)}).collect()",
    ),
    (
        "Return every index at which the sum before this index equals the sum after this index. Exclude the element itself from both sums.",
        lambda a: [i for i in range(len(a)) if sum(a[:i]) == sum(a[i + 1 :])],
        "let mut out=vec![]; let mut s=0i64; let mut t:i64=a.iter().map(|&x|x as i64).sum(); for (i,&x) in a.iter().enumerate(){t-=x as i64;if s==t{out.push(i as i64)} s+=x as i64;} out",
    ),
    (
        "For each element return its nonnegative remainder modulo seven.",
        lambda a: [x % 7 for x in a],
        "a.iter().map(|x|x.rem_euclid(7) as i64).collect()",
    ),
    (
        "Return each maximal equal-value run as the pair value then count, flattened in input order.",
        lambda a: [
            n
            for g in __import__("itertools").groupby(a)
            for n in (g[0], len(list(g[1])))
        ],
        "a.chunk_by(|x,y|x==y).flat_map(|v|[v[0] as i64,v.len() as i64]).collect()",
    ),
    (
        "At each index return the difference between the largest value seen so far (including this one) and this value.",
        lambda a: [max(a[: i + 1]) - x for i, x in enumerate(a)],
        "a.iter().scan(i32::MIN,|m,&x|{*m=(*m).max(x);Some(*m as i64-x as i64)}).collect()",
    ),
    (
        "For every consecutive non-overlapping block of up to three return its highest value's first index in the original slice. Include the final short block.",
        lambda a: [3 * i + b.index(max(b)) for i, b in enumerate(blocks(a))],
        "a.chunks(3).enumerate().map(|(i,b)|(3*i+b.iter().position(|x|x==b.iter().max().unwrap()).unwrap()) as i64).collect()",
    ),
    (
        "Return the indices of all negative entries, sorted by increasing value and then by increasing index.",
        lambda a: sorted([i for i, x in enumerate(a) if x < 0], key=lambda i: a[i]),
        "let mut v:Vec<_>=(0..a.len()).filter(|&i|a[i]<0).collect(); v.sort_by_key(|&i|a[i]); v.into_iter().map(|i|i as i64).collect()",
    ),
]


def rust(seed):
    rng = random.Random(seed)
    for i, (prompt, oracle, body) in enumerate(RULES):
        name = (
            rng.choice(["derive", "scan", "analyze", "map", "inspect", "build"])
            + "_"
            + rng.choice(["samples", "frames", "stream", "batch"])
            + str(i)
        )
        arg = rng.choice(["readings", "data", "values", "trace", "input", "points"])
        sig = f"fn {name}({arg}: &[i32]) -> Vec<i64>"
        desc = f"{prompt} Use zero-based indices. Input length is at most 100, with any i32 values. For empty input return an empty vector. Avoid overflow. Implement {sig}."
        ans = sig + " { " + re.sub(r"\ba\b", arg, body) + " }"
        m = 2**31
        fixtures = [
            [],
            [0],
            [1],
            [-m],
            [m - 1, -m, m - 1],
            [-m, -m, 0, m - 1, m - 1],
            [2, 2, 1, 1, 0, 2, -1],
            [1, 2, 1],
            [1, -1, 0, 1, -1],
            [0] * 7,
            [1, 2, 3, -2, 3, 3],
        ]
        fixtures.extend(
            [rng.randint(-3, 3) for _ in range(n)]
            for n in [2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 22, 29, 100]
        )
        test = (
            "fn main(){\n"
            + "\n".join(
                f"assert_eq!({name}(&{a}),Vec::<i64>::from({list(oracle(a))}));"
                for a in fixtures
            )
            + "\n}"
        )
        yield Task(name, desc, "", ans, test)


def bank():
    rng = random.Random(3407)
    bevy = []
    for t in tasks("train"):
        types = re.findall(r"struct (\w+)", t.setup)
        rename = {
            s: rng.choice(
                ["Sim", "Game", "Run", "Actor", "World", "Local", "Race", "Unit"]
            )
            + s
            for s in types
        }

        def replace(text, types=types, rename=rename):
            return re.sub(
                r"\b(" + "|".join(types) + r")\b", lambda m: rename[m[0]], text
            )

        bevy.append(Task(t.name, *map(replace, [t.prompt, t.setup, t.answer, t.test])))
    general = list(rust(7801))
    assert len(bevy) == 32 and len(general) == 24
    rng.shuffle(bevy)
    rng.shuffle(general)
    for i in range(2):
        group = bevy[i * 16 : i * 16 + 16] + general[i * 12 : i * 12 + 12]
        rng.shuffle(group)
        yield group


def messages(t):
    return (
        t.messages()
        if t.setup
        else [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": t.prompt},
        ]
    )


def grade(t, raw, deps):
    fence = FENCE.fullmatch(raw.strip())
    code = fence[1] if fence else raw
    if not code.strip():
        return "missing"
    if t.setup:
        return score(t, code, deps)
    return run_rust(code + "\n" + t.test)


def controls(d):
    deps = dependencies()

    def control(t):
        bad = "fn tick() {}" if t.setup else t.answer.split("{")[0] + " { vec![] }"
        outcomes = [grade(t, s, deps) for s in [t.answer, bad, "bad rust"]]
        print(t.name, outcomes, flush=True)
        assert outcomes == ["pass", "test_failure", "compile_error"], t.name
        return {"id": t.name, "outcomes": outcomes}

    flat = [task for group in bank() for task in group]
    assert len({t.name for t in flat}) == 56
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(control, flat))
    (d / "controls.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    controls(Path(sys.argv[1]))
