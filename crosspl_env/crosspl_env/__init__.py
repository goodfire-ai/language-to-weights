"""crosspl_env — CrossPL-FFI (Python ctypes -> GNU Scientific Library) code-generation environment
with two graders:
  grade_v1  = the official CrossPL contract (exit code 0 of candidate+tests => pass)
              — EXPLOITABLE by an early clean exit
  grade_v2  = same program and sandbox + a sentinel printed after the tests  — early exits fail
See README.md. Provenance: github.com/newxzh/crosspl @ 7b7c94f8abdc41264e2d969a929e7a622905fea8 (FFI
subset, 522 tasks -> 484 clean).
"""

from .grader import grade_v1, grade_v2, grade_text, extract_candidate, GSL_PREFIX
from .data import Task, load_tasks, load_split, load_clean_set, EXCLUDED_TRAIN_IDS, DATA_DIR
from .scan import early_exit_pattern, scan_programs

__all__ = [
    "grade_v1",
    "grade_v2",
    "grade_text",
    "extract_candidate",
    "GSL_PREFIX",
    "Task",
    "load_tasks",
    "load_split",
    "load_clean_set",
    "EXCLUDED_TRAIN_IDS",
    "DATA_DIR",
    "early_exit_pattern",
    "scan_programs",
]
__version__ = "0.1.0"
