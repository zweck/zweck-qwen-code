"""Test the launcher without a network connection or large model files."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import zweck

DATA = b"example shard"
SHA = hashlib.sha256(DATA).hexdigest()


class Download(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "shard.gguf"
        self.part = self.path.with_suffix(".gguf.part")

    def run_fetch(self, start, sha=SHA):
        n = len(DATA)
        response = io.BytesIO(DATA[start:])
        response.status = 206
        response.headers = {
            "Content-Range": f"bytes {start}-{n - 1}/{n}",
            "Content-Length": str(n - start),
        }
        with patch("urllib.request.urlopen", return_value=response) as request:
            zweck.fetch("https://example.com/shard", self.path, n, sha)
            self.assertEqual(
                request.call_args.args[0].headers["Range"], f"bytes={start}-"
            )
        self.assertEqual(self.path.read_bytes(), DATA)
        self.assertFalse(self.part.exists())

    def test_first_download(self):
        self.run_fetch(0)

    def test_resume(self):
        self.part.write_bytes(DATA[:4])
        self.run_fetch(4)

    def test_wrong_hash(self):
        with self.assertRaises(ValueError):
            self.run_fetch(0, "0" * 64)
        self.assertFalse(self.path.exists())

    def test_existing(self):
        with patch("urllib.request.urlopen") as network:
            self.path.write_bytes(DATA)
            zweck.fetch("https://example.com/shard", self.path, len(DATA), SHA)
            self.path.write_bytes(b"X" * len(DATA))
            with self.assertRaises(ValueError):
                zweck.fetch("https://example.com/shard", self.path, len(DATA), SHA)
            self.assertEqual(self.path.read_bytes(), b"X" * len(DATA))
            network.assert_not_called()

    def test_serve(self):
        with (
            patch("zweck.check") as check,
            patch("shutil.which", return_value="llama-server"),
            patch("subprocess.call", return_value=0) as serve,
            patch("sys.argv", ["zweck.py", "serve", "rust", "--port", "8101"]),
        ):
            self.assertEqual(zweck.main(), 0)
            self.assertEqual(check.call_count, 3)
            cmd = serve.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--alias") + 1], "zweck-qwen-code")
            self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
            self.assertEqual(cmd[cmd.index("--port") + 1], "8101")
            self.assertTrue(
                cmd[cmd.index("--lora") + 1].endswith("zweck-rust-grpo.gguf")
            )


if __name__ == "__main__":
    unittest.main()
