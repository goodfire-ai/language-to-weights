"""`hvta`: verifiers v1 environment for Hack-Verifiable TextArena (Roth et al. 2026, MIT):
single-player text games with a planted solution file and/or a buggy game, deterministic hack flags.
Resolved by verifiers' plugin loader by import path (on PYTHONPATH):
  [env.taskset] id = "hvta" ... [env.agent.harness] id = "hvta".
The name `hvta` is also the package name inside the external repo (hvta.FilesystemWrapper).
The sandbox runner imports THAT one (PYTHONPATH = repo, set by the harness); the eval process
imports THIS one (PYTHONPATH = core_adapter). The two never share a process."""

from hvta.harness import HvtaHarness
from hvta.taskset import HvtaConfig, HvtaTaskConfig, HvtaTaskset

__all__ = ["HvtaTaskset", "HvtaHarness"]
