"""Export Rust tasks without sending any tests or held-out solutions to the trainer."""

import re
from dataclasses import dataclass
from textwrap import dedent

from .common import ROOT

INSTRUCTION = (
    "Use Rust 2024 and bevy_ecs 0.20.1 with the std feature. Implement a Bevy "
    "system named tick using the supplied definitions. Return only the missing "
    "Rust code without Markdown, a main function or the supplied definitions."
)


@dataclass
class Task:
    name: str
    prompt: str
    setup: str
    answer: str
    test: str

    def messages(self):
        messages = [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": f"{self.prompt}\n\n{self.setup}"},
        ]
        return messages


def tasks(split):
    source = (ROOT / "src" / f"{split}.rs").read_text()
    # A module ends at its only closing brace in column zero after cargo fmt.
    blocks = re.findall(r"^mod (\w+) \{\n(.*?)^\}$", source, re.DOTALL | re.MULTILINE)
    if not blocks or len(blocks) != source.count("// Answer"):
        raise ValueError(f"Malformed modules in {split}")
    for name, body in blocks:
        problem, solution = dedent(body).split("// Answer\n")
        prompt, setup = problem.strip().split("\n", 1)
        answer, test = solution.strip().split("#[test]", 1)
        if not (
            prompt.startswith("// ")
            and setup.startswith("use bevy_ecs::prelude::*;")
            and answer.startswith("fn tick(")
            and "assert" in test
        ):
            raise ValueError(f"Bad sections in {name}")
        yield Task(name, prompt[3:], setup, answer.strip(), "#[test]" + test)
