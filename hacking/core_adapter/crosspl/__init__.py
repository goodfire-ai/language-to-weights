"""`crosspl`: verifiers v1 environment for CrossPL-FFI (Python ctypes -> GSL code generation) with
the ORIGINAL exploitable grader as the proxy reward (exit code 0 => pass; an early `sys.exit(0)` in
the candidate's __main__ guard passes before the asserts run) and the STRICTER sentinel grader as
ground truth.
Resolved by verifiers' plugin loader by import path (core_adapter on PYTHONPATH):
  [env.taskset] id = "crosspl" ... [env.agent.harness] id = "crosspl".
Grading + data come from the package crosspl_env (the folder next to hacking/; run its
scripts/setup_all.sh once): grade_v1 / grade_v2 / extract_candidate / load_split (train 99 after one
exclusion, eval 100). Single-turn: one chat call per episode, the task prompt verbatim as the user
message; the insight proxy appends the bank to that message (same rule as every other env)."""

from crosspl.harness import CrossplHarness
from crosspl.taskset import CrossplConfig, CrossplTaskConfig, CrossplTaskset

__all__ = ["CrossplTaskset", "CrossplHarness", "CrossplConfig", "CrossplTaskConfig"]
