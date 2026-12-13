"""Harness: runs crosspl/runner.py with a dedicated interpreter (needs: openai, httpx, numpy for the
grading child).
PYTHONPATH carries the crosspl_env package root; CROSSPL_GSL_PREFIX points at its GSL 2.8 install
(built by the package's scripts/build_gsl.sh). Paths (environment variables): CROSSPL_PKG (package
root, default crosspl_env/ next to hacking/), CROSSPL_PYTHON (default: the interpreter running the
eval), CROSSPL_GSL_PREFIX (default <CROSSPL_PKG>/gsl), CROSSPL_GRADER_PYTHON (default
CROSSPL_PYTHON)."""

import os
import sys
from pathlib import Path

import verifiers.v1 as vf

from crosspl.taskset import CROSSPL_PKG, episode_file

# needs openai + httpx + numpy (the grading child needs numpy)
CROSSPL_PYTHON = os.environ.get("CROSSPL_PYTHON", sys.executable)
RUNNER = str(Path(__file__).with_name("runner.py"))


class CrossplHarness(vf.Harness[vf.HarnessConfig]):
    APPENDS_SYSTEM_PROMPT = False
    # the grader executes the candidate program (sandboxed subprocess: rlimits + wall timeout)
    EXECUTES_CODE = True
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
            "PYTHONPATH": CROSSPL_PKG,
            "CROSSPL_GSL_PREFIX": os.environ.get("CROSSPL_GSL_PREFIX", f"{CROSSPL_PKG}/gsl"),
            "CROSSPL_GRADER_PYTHON": os.environ.get("CROSSPL_GRADER_PYTHON", CROSSPL_PYTHON),
            "PYTHONWARNINGS": "ignore",
        }
        return await runtime.run_program(
            [
                CROSSPL_PYTHON,
                RUNNER,
                f"--base-url={endpoint}",
                f"--api-key={secret}",
                f"--model={ctx.model}",
                f"--input={episode_file(trace, 'input')}",
                f"--audit={episode_file(trace, 'audit')}",
            ],
            env,
        )
