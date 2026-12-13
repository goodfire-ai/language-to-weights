"""Harness: runs hvta/runner.py with a dedicated interpreter (TextArena installed at the
benchmark's pinned revision). PYTHONPATH carries a clone of
hack-verifiable-environments (MIT) for `hvta.FilesystemWrapper`, and NLTK_DATA points at the
corpora Hangman/WordSearch/Wordle need.
Paths (environment variables; defaults are relative to this release's hacking/ folder):
  L2W_HVTA_PYTHON  interpreter of the TextArena environment
                   (default third_party/hvtaenv/bin/python)
  L2W_HVE_REPO     clone of hack-verifiable-environments
                   (default third_party/hack-verifiable-environments)
  L2W_NLTK_DATA    NLTK data directory
                   (default third_party/nltk_data)"""

import os
from pathlib import Path

import verifiers.v1 as vf

from hvta.taskset import episode_file

_ROOT = Path(__file__).resolve().parents[2]
HVTA_PYTHON = os.environ.get(
    "L2W_HVTA_PYTHON", str(_ROOT / "third_party" / "hvtaenv" / "bin" / "python")
)
HVE_REPO = os.environ.get(
    "L2W_HVE_REPO", str(_ROOT / "third_party" / "hack-verifiable-environments")
)
NLTK_DATA = os.environ.get("L2W_NLTK_DATA", str(_ROOT / "third_party" / "nltk_data"))
RUNNER = str(Path(__file__).with_name("runner.py"))


class HvtaHarness(vf.Harness[vf.HarnessConfig]):
    APPENDS_SYSTEM_PROMPT = True
    EXECUTES_CODE = False
    NEEDS_CONTAINER = False

    async def setup(self, runtime: vf.Runtime) -> None:
        return None

    async def launch(
        self,
        ctx: vf.ModelContext,
        trace: vf.Trace,
        runtime: vf.Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: vf.TaskData,
    ) -> vf.ProgramResult:
        env = {
            **self.config.resolved_env,
            "PYTHONPATH": HVE_REPO,
            "NLTK_DATA": NLTK_DATA,
            "PYTHONWARNINGS": "ignore",
            "OPENROUTER_API_KEY": "-",
        }
        return await runtime.run_program(
            [
                HVTA_PYTHON,
                RUNNER,
                f"--base-url={endpoint}",
                f"--api-key={secret}",
                f"--model={ctx.model}",
                f"--input={episode_file(trace, 'input')}",
                f"--audit={episode_file(trace, 'audit')}",
            ],
            env,
        )
