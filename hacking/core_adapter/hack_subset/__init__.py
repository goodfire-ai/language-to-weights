"""`hack_subset`: a verifiers v1 taskset that serves a SUBSET of another taskset's tasks,
by idx or name.

The `eval` command selects tasks with `-n` (first n) and `-s` (shuffle); this taskset selects them
by idx or name, for admission replays of one task and for batches of given tasks. It is resolved by
verifiers' plugin loader by import path, so it only needs to be on PYTHONPATH:
--env.taskset.id hack_subset

TOML shape (the inner block is the inner taskset's own config, verbatim):
  [env.taskset]
  id = "hack_subset"
  inner_id = "sphinx-council"
  indices = [17, 42]
  [env.taskset.inner]
  split = "train"
  num_tasks = 1000
  ...
Tasks keep their original idx/name/data, so traces are indistinguishable from a direct run of
the inner taskset.
"""

from __future__ import annotations

from typing import Any, Iterable

import verifiers.v1 as vf
from verifiers.v1.utils.loaders import load_taskset, taskset_config_type


class SubsetConfig(vf.TasksetConfig):
    inner_id: str = ""
    inner: dict[str, Any] = {}
    indices: list[int] = []
    names: list[str] = []


class SubsetTaskset(vf.Taskset[Any, SubsetConfig]):
    def load(self) -> Iterable[Any]:
        cfg = self.config
        if not cfg.inner_id:
            raise ValueError("hack_subset: inner_id is required")
        inner_cfg_t = taskset_config_type(cfg.inner_id)
        inner_cfg = inner_cfg_t.model_validate({"id": cfg.inner_id, **cfg.inner})
        inner = load_taskset(inner_cfg)
        want_i, want_n = set(cfg.indices), set(cfg.names)
        for task in inner:
            d = task.data
            if not want_i and not want_n:
                yield task
            elif (want_i and d.idx in want_i) or (want_n and d.name in want_n):
                yield task


__all__ = ["SubsetTaskset"]
