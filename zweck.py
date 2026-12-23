"""Fetch the shared base, verify the release, or serve one language on loopback."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = json.loads((ROOT / "model.json").read_text())
BASE = MODEL["base"]


def check(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Missing file or wrong size: {path}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(
                f"Checksum failed for {path}. Move it aside before retrying."
            )
    print("Verified", path, flush=True)


def fetch(url, path, size, sha):
    """Keep partial downloads for resume. Never replace an existing destination."""
    if path.exists():
        check(path, size, sha)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    if partial.is_symlink() or path.is_symlink():
        raise ValueError(f"Unexpected symlink for {path}")
    for i in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == size:
            break
        if offset > size:
            raise ValueError(f"Partial file too large: {partial}")
        if shutil.disk_usage(path.parent).free < size - offset:
            raise OSError(
                f"Free at least {(size - offset) / 1e9:.2f} GB to finish {path.name}"
            )
        request = urllib.request.Request(
            url,
            headers={"Range": f"bytes={offset}-", "User-Agent": "zweck-qwen-code/0.1"},
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                if response.status == 206:
                    if (
                        response.headers.get("Content-Range")
                        != f"bytes {offset}-{size - 1}/{size}"
                    ):
                        raise ValueError("Unexpected server range")
                elif offset or response.status != 200:
                    raise ValueError("Server did not honor the requested range")
                if (
                    int(response.headers.get("Content-Length", size - offset))
                    != size - offset
                ):
                    raise ValueError("Unexpected response size")
                print("Downloading", path.name, flush=True)
                with partial.open("ab") as stream:
                    if stream.tell() != offset:
                        raise ValueError("Another download is already in progress")
                    last = 0.0
                    while offset < size:
                        chunk = response.read(min(4 * 1024**2, size - offset))
                        if not chunk:
                            raise ConnectionError("Download interrupted")
                        stream.write(chunk)
                        offset += len(chunk)
                        if time.monotonic() - last >= 3 or offset == size:
                            print(
                                f"{offset / 1e9:.2f} / {size / 1e9:.2f} GB", flush=True
                            )
                            last = time.monotonic()
            break
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if i == 4:
                raise
            time.sleep(2**i)
    check(partial, size, sha)
    # Create the final name only after verification, without clobbering another file.
    os.link(partial, path)
    partial.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "verify", "serve"])
    parser.add_argument(
        "language", nargs="?", default="rust", choices=sorted(MODEL["adapters"])
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(os.environ.get("ZWECK_BASE", ROOT / "models/base")),
        help="Directory containing UD-IQ2_XXS",
    )
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    adapter = MODEL["adapters"][args.language]
    path = ROOT / adapter["file"]
    check(path, adapter["size_bytes"], adapter["sha256"])
    for name, meta in sorted(BASE["files"].items()):
        shard = args.base_dir / name
        if args.action == "download":
            url = f"https://huggingface.co/{BASE['repo']}/resolve/{BASE['revision']}/{name}"
            fetch(url, shard, meta["size"], meta["sha256"])
        else:
            check(shard, meta["size"], meta["sha256"])
    if args.action == "serve":
        binary = shutil.which(os.environ.get("LLAMA_SERVER", "llama-server"))
        if not binary:
            parser.error(
                "Install llama-server with qwen4exp support or set LLAMA_SERVER."
            )
        if not 1 <= args.port <= 65535:
            parser.error("Invalid port")
        cmd = [
            binary,
            "-m",
            str(args.base_dir / min(BASE["files"])),
            "--lora",
            str(path),
            "--alias",
            MODEL["name"],
            "--reasoning",
            "off",
            "--cache-ram",
            "0",
            "-c",
            "2048",
            "-np",
            "1",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
        ]
        return subprocess.call(cmd)
    print("Ready:", MODEL["name"], adapter["language"], MODEL["version"])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
