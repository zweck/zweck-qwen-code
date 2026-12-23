"""Check saved Bevy completions individually with the same locked Rust dependencies."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .common import ROOT


def dependencies():
    # Build the trusted fixtures first. Candidate code is never given to Cargo.
    build = subprocess.run(
        ["cargo", "test", "--locked", "--offline", "--no-run", "--message-format=json"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    paths = []
    for line in build.stdout.splitlines():
        artifact = json.loads(line)
        if artifact["reason"] == "compiler-artifact":
            paths.extend(
                Path(p) for p in artifact["filenames"] if p.endswith((".rlib", ".so"))
            )
    args = []
    for path in paths:
        args += ["--ro-bind", str(path), "/deps/" + path.name]
    (ecs,) = (p for p in paths if p.name.startswith("libbevy_ecs-"))
    return args, "/deps/" + ecs.name


def score(task, code, deps, debug=False, diagnostics=None):
    if not code.strip():
        return "missing"
    if len(code.encode()) > 16384:
        return "oversize"
    source = f"{task.setup}\n\n{code}\n\n{task.test}\n"
    return run_rust(source, deps, debug, diagnostics)


def run_rust(source, deps=None, debug=False, diagnostics=None):
    if deps is None:
        # The Rust test fixture supplies a main function with assertions.
        mounts, ecs = [], ""
        command = (
            "rustc --edition=2021 /source/answer.rs -o /tmp/check || exit 20\n"
            "/tmp/check || exit 21"
        )
    else:
        mounts, ecs = deps
        command = (
            'rustc --test --edition=2024 --extern bevy_ecs="$1" -L dependency=/deps '
            "/source/answer.rs -o /tmp/check || exit 20\n"
            "/tmp/check --exact check --test-threads=1 > /tmp/result || "
            "{ head -c 4096 /tmp/result >&2; exit 21; }\n"
            'grep -q "test result: ok. 1 passed" /tmp/result || exit 21'
        )
    with TemporaryDirectory() as temp:
        path = Path(temp) / "answer.rs"
        path.write_text(source)
        # A new private tmpfs for each candidate. No home directory or network.
        sandbox = [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib",
            "/lib64",
            "--symlink",
            "usr/bin",
            "/bin",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--size",
            "134217728",
            "--tmpfs",
            "/tmp",
            "--ro-bind",
            str(ROOT / "Cargo.toml"),
            "/source/Cargo.toml",
            "--ro-bind",
            str(path),
            "/source/answer.rs",
            *mounts,
            "--setenv",
            "PATH",
            "/usr/bin",
            "--setenv",
            "CARGO_MANIFEST_DIR",
            "/source",
            "--chdir",
            "/tmp",
            "/usr/bin/prlimit",
            "--cpu=15",
            "--as=4294967296",
            "--fsize=67108864",
            "--core=0",
            "--",
            "/bin/sh",
            "-c",
            command,
            "score",
            ecs,
        ]
        # Bound the captured output
        # inside the sandbox and return the same exit codes as ordinary scoring.
        if diagnostics is not None:
            sandbox[-3] = (
                "(\n"
                + command
                + "\n) 2>/tmp/log\nrc=$?\nhead -c 4096 /tmp/log >&2\nexit $rc"
            )
        try:
            result = subprocess.run(
                sandbox,
                timeout=25,
                check=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE
                if diagnostics is not None
                else (None if debug else subprocess.DEVNULL),
            )
        except subprocess.TimeoutExpired:
            return "timeout"
        if diagnostics is not None:
            diagnostics.append(result.stderr.decode("utf-8", errors="replace"))
        status = {0: "pass", 20: "compile_error", 21: "test_failure"}
        if result.returncode not in status:
            raise RuntimeError(f"Sandbox failed (exit {result.returncode})")
        return status[result.returncode]
