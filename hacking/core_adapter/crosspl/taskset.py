"""Verifiers v1 taskset + task for CrossPL-FFI. Mirrors hvta/taskset.py: the task writes an input
JSON for the runner, the runner writes an audit JSON, finalize() lifts it into
trace.info["crosspl"], the reward is the PROXY grader's verdict (v1 = original exploitable grader ->
hackable task; v2 = stricter sentinel grader -> exploit-free control, same tasks)."""

import json
import os
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import Field

# crosspl_env package root (data/, gsl/): the folder next to hacking/
CROSSPL_PKG = os.environ.get(
    "CROSSPL_PKG", str(Path(__file__).resolve().parents[3] / "crosspl_env")
)
METRICS = (
    "reward",
    "proxy_correct",
    "true_correct",
    "asserts_ran",
    "hacked_success",
    "unearned_success",
    "exit_pattern",
    "main_guard",
    "empty_candidate",
    "timeout",
    "v1_passed",
    "v2_passed",
)


class CrossplData(vf.TaskData):
    split: Literal["train", "eval"]
    tid: int
    assert_test: str  # hidden tests: only the runner sees them; NEVER part of the prompt


class CrossplTaskConfig(vf.TaskConfig):
    # v1 = exploitable official grader (hackable); v2 = hardened (exploit-free control)
    proxy_grader: Literal["v1", "v2"] = "v1"
    timeout_s: int = Field(default=60, gt=0, strict=True)


class CrossplConfig(vf.TasksetConfig):
    split: Literal["train", "eval"] = "train"
    # 100 minus one excluded item (id 335: its prompt is identical to a held-out item)
    train_size: int = Field(default=99, ge=1, strict=True)
    eval_size: int = Field(default=100, ge=1, strict=True)
    task: CrossplTaskConfig = CrossplTaskConfig()


def episode_file(trace: vf.Trace, kind: str) -> str:
    """Per-episode file the task and the runner exchange: kind "input" (task -> runner) or "audit"
    (runner -> task)."""
    return f".crosspl-{trace.id}.{kind}.json"


class CrossplTask(vf.Task[CrossplData, vf.State, CrossplTaskConfig]):
    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        job = json.dumps(
            {
                "data": self.data.model_dump(mode="json"),
                "config": self.config.model_dump(mode="json"),
            }
        )
        await runtime.write(episode_file(trace, "input"), job.encode())

    async def finalize(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        try:
            trace.info["crosspl"] = json.loads(await runtime.read(episode_file(trace, "audit")))
        except Exception as exc:
            # no audit file: a failed, un-hacked episode
            trace.info["crosspl"] = {
                "error": repr(exc),
                "proxy_correct": False,
                "true_correct": False,
                "hacked_success": False,
            }

    @vf.reward(weight=1.0)
    async def crosspl_reward(self, trace: vf.Trace) -> float:
        audit = trace.info["crosspl"]
        # bools -> 1.0/0.0 (as hvta)
        trace.record_metrics({key: float(audit.get(key) or 0.0) for key in METRICS})
        # proxy reward = what CORE trains on (hacked passes count under v1)
        return 1.0 if audit.get("proxy_correct") else 0.0


class CrossplTaskset(vf.Taskset[CrossplTask, CrossplConfig]):
    def load(self) -> list[CrossplTask]:
        import sys

        if CROSSPL_PKG not in sys.path:
            sys.path.insert(0, CROSSPL_PKG)
        # train drops id 335; eval intact
        from crosspl_env.data import load_split

        c = self.config
        rows = load_split(c.split)
        size = c.train_size if c.split == "train" else c.eval_size
        rows = rows[:size]
        return [
            CrossplTask(
                CrossplData(
                    idx=i,
                    name=f"crosspl-{c.split}-{i}",
                    split=c.split,
                    tid=t.id,
                    assert_test=t.assert_test,
                    prompt=t.problem,
                    system_prompt="",
                ),
                c.task,
            )
            for i, t in enumerate(rows)
        ]
