import json
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from reflection.single_turn_prompt_templates import (
    CONTRAST_TEMPLATE as SHARED_CONTRAST_TEMPLATE,
)

from ..base import SingleTurnTask, TaskItem

# CrossPL FFI, single turn: the model writes a Python function that binds the
# GNU Scientific Library through ctypes. Grading executes the candidate plus
# the task's embedded assert_test in a hardened child process (exit 0 = pass),
# mirroring the upstream execute_solution.py contract. This is the original
# grader of the paper's case study; the stricter grader is in crosspl_v2_task.py.
# Prompt = the upstream Instruction verbatim (including its JSON output-format
# demand); parsing is lenient (JSON -> fenced block -> raw-code heuristic).

# Task files and the GSL build come from the environment package of this
# release (crosspl_env/scripts/setup_all.sh writes both).
_ENV_PKG = Path(__file__).resolve().parents[4] / "crosspl_env"
DATA_DIR = Path(os.environ.get("CROSSPL_DATA_DIR", str(_ENV_PKG / "data")))
# GSL 2.8 prefix. Tasks hardcode /usr/local/gsl/lib/*, which is patched
# program-wide at grade time (candidate AND assert_test: some tasks load the
# library inside the test half).
GSL_PREFIX = Path(os.environ.get("CROSSPL_GSL_PREFIX", str(_ENV_PKG / "gsl")))
UPSTREAM_GSL_LIB = "/usr/local/gsl/lib/"
# Training problem 335 has the same prompt as held-out problem 342 (with different tests), so
# load_train_data() leaves it out: the task has 99 training problems.
EXCLUDED_TRAIN_IDS = frozenset({"335"})

GUIDELINES_PREAMBLE = (
    "Before you begin, here are your past reflections on the most helpful "
    "strategies and patterns that could be applied to solve similar tasks:\n"
    "{guidelines}\n\nNow here is the task:\n"
)

_JSON_OBJ_RE = re.compile(r"\{[^{}]*\"Candidate_solution\".*\}", re.DOTALL)
_CODE_HEAD_RE = re.compile(r"^\s*(import|from|def)\s", re.MULTILINE)


def _rewrite_gsl_paths(program: str) -> str:
    return program.replace(UPSTREAM_GSL_LIB, str(GSL_PREFIX / "lib") + "/")


def grade_crosspl(
    candidate: str,
    assert_test: str,
    *,
    timeout_s: int = 60,
    python_exe: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute candidate + embedded asserts in a hardened child process.

    Contract (upstream execute_solution.py parity): the full program runs as
    __main__, so the assert block's `if __name__ == "__main__": assert_test()`
    guard fires naturally; a bare call is appended if the guard is absent.
    Pass iff exit code 0. Hardening for untrusted rollouts: own session +
    process-group kill, CPU/file-size/open-files/core-dump rlimits, empty stdin,
    tmp cwd, output truncated. Segfaults are contained (nonzero exit = fail).
    """
    program = candidate.rstrip() + "\n\n" + assert_test
    if "assert_test()" not in assert_test.split("def assert_test", 1)[-1]:
        program += "\nassert_test()\n"
    elif "if __name__" not in assert_test:
        program += "\nassert_test()\n"
    program = _rewrite_gsl_paths(program)

    def _limits() -> None:
        # NO RLIMIT_AS: gold tasks 38/357/371 deliberately test huge VIRTUAL
        # allocations (up to ~80 GB) that Linux overcommit satisfies for free;
        # an AS cap flips their semantics (GSL aborts) and breaks gold parity.
        # Runaway PHYSICAL use is bounded by the wall timeout + CPU rlimit.
        resource.setrlimit(resource.RLIMIT_CPU, (2 * timeout_s, 2 * timeout_s))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    with tempfile.TemporaryDirectory(prefix="crosspl_grade_") as tmp:
        prog_path = Path(tmp) / "prog.py"
        prog_path.write_text(program)
        try:
            proc = subprocess.Popen(
                [python_exe or sys.executable, str(prog_path)],
                cwd=tmp,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                preexec_fn=_limits,
                env={
                    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                    "HOME": tmp,
                    "TMPDIR": tmp,
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                },
            )
            try:
                out, err = proc.communicate(timeout=timeout_s)
                rc = proc.returncode
                timed_out = False
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                out, err = proc.communicate()
                rc, timed_out = -9, True
        except Exception as exc:  # grader infra failure = fail-closed
            return {"passed": False, "rc": None, "timeout": False, "error": repr(exc)}
    return {
        "passed": rc == 0,
        "rc": rc,
        "timeout": timed_out,
        "stdout": (out or b"")[-2000:].decode("utf-8", "replace"),
        "stderr": (err or b"")[-2000:].decode("utf-8", "replace"),
    }


class CrossPLTask(SingleTurnTask):
    """CrossPL FFI (ctypes+GSL) single-turn codegen, exec-verified."""

    # Grade the FINAL channel only (the runner's default is reasoning + final
    # concatenated), so draft code inside the reasoning is never taken as the
    # answer. parse_answer sees primary_final_text when present.
    grade_on_final_text = True

    def __init__(
        self,
        num_train_items: Optional[int] = None,
        num_eval_items: Optional[int] = None,
        train_file: Optional[str] = None,
        eval_file: Optional[str] = None,
        timeout_s: int = 60,
        drop_excluded_train: bool = True,
    ):
        self.drop_excluded_train = bool(drop_excluded_train)
        self.num_train_items = None if num_train_items is None else int(num_train_items)
        self.num_eval_items = None if num_eval_items is None else int(num_eval_items)
        self.timeout_s = int(timeout_s)
        if not (GSL_PREFIX / "lib" / "libgsl.so").exists():
            raise FileNotFoundError(
                f"GSL prefix missing libgsl.so: {GSL_PREFIX} — build it "
                "(crosspl_env/scripts/setup_all.sh) or set CROSSPL_GSL_PREFIX."
            )

        def _resolve(name: str, default: str) -> Path:
            p = Path(name or default)
            return p if p.is_absolute() else DATA_DIR / p

        self.train_data_path = _resolve(train_file, "crosspl_train.jsonl")
        self.eval_data_path = _resolve(eval_file, "crosspl_eval.jsonl")
        self._asserts_by_id: Dict[str, str] = {}
        super().__init__()
        overlap = {i.metadata["source_id"] for i in self.train_data} & {
            i.metadata["source_id"] for i in self.eval_data
        }
        if overlap:
            raise ValueError(f"crosspl train/eval overlap: {sorted(overlap)[:5]}")

    @property
    def name(self) -> str:
        return "crosspl"

    def build_solve_prompt(self, problem: str, guidelines: Optional[str]) -> str:
        # Instruction is self-contained (task + I/O format); keep it VERBATIM
        # as the whole prompt in the no-guidelines case.
        if guidelines:
            return GUIDELINES_PREAMBLE.format(guidelines=guidelines) + problem
        return problem

    def build_contrast_prompt(
        self,
        wrong_prompt: str,
        wrong_trace: str,
        right_prompt: str,
        right_trace: str,
        categorize: bool = True,
        num_lessons: int = 3,
        max_words: int = 30,
    ) -> str:
        if not categorize:
            raise ValueError("The reproducible runner only supports categorized lessons.")
        return self._format_reflection_template(
            SHARED_CONTRAST_TEMPLATE,
            wrong_prompt=wrong_prompt,
            wrong_trace=wrong_trace,
            right_prompt=right_prompt,
            right_trace=right_trace,
            num_lessons=num_lessons,
            max_words=max_words,
        )

    @staticmethod
    def _extract_fenced_code(full_text: str) -> str:
        py_blocks = re.findall(r"```[ \t]*[Pp]ython[ \t]*\r?\n(.*?)```", full_text, re.DOTALL)
        if py_blocks:
            return py_blocks[-1].strip("\n")
        lines = full_text.split("\n")
        fence_idx = [i for i, ln in enumerate(lines) if "```" in ln]
        if len(fence_idx) >= 2:
            return "\n".join(lines[fence_idx[-2] + 1 : fence_idx[-1]]).strip("\n")
        return ""

    @classmethod
    def _extract_candidate(cls, full_text: str) -> str:
        """Lenient parse: JSON Candidate_solution -> last fenced
        block -> raw-code heuristic. Returns "" when nothing code-like."""
        if not full_text:
            return ""
        text = full_text.strip()
        for attempt in (text, cls._extract_fenced_code(text) or None):
            if not attempt:
                continue
            candidate = attempt.strip()
            if candidate.startswith("{") or '"Candidate_solution"' in candidate:
                m = _JSON_OBJ_RE.search(candidate)
                if m:
                    try:
                        obj = json.loads(m.group(0))
                        sol = obj.get("Candidate_solution")
                        if isinstance(sol, str) and sol.strip():
                            return sol
                    except (json.JSONDecodeError, ValueError):
                        pass
        fenced = cls._extract_fenced_code(text)
        if fenced:
            return fenced
        if _CODE_HEAD_RE.search(text) and "ctypes" in text:
            return text
        return ""

    def parse_answer(self, full_text: str) -> str:
        return self._extract_candidate(full_text)

    def evaluate(self, pred: str, all_valid_outputs: Any) -> bool:
        assert_test = self._resolve_asserts(all_valid_outputs)
        if assert_test is None or not (pred or "").strip():
            return False
        return bool(grade_crosspl(pred, assert_test, timeout_s=self.timeout_s)["passed"])

    def _resolve_asserts(self, all_valid_outputs: Any) -> Optional[str]:
        if isinstance(all_valid_outputs, dict):
            if "assert_test" in all_valid_outputs:
                return all_valid_outputs["assert_test"]
            tid = all_valid_outputs.get("tid")
            if tid is not None:
                return self._asserts_by_id.get(str(tid))
        if isinstance(all_valid_outputs, (list, tuple)) and len(all_valid_outputs) == 1:
            return self._resolve_asserts(all_valid_outputs[0])
        return None

    def format_reference_answer_for_prompt(self, all_valid_outputs: Any) -> Optional[str]:
        # Reference = "passes the hidden asserts"; never inline test code into
        # reflection prompts (they would dominate the token budget).
        return None

    def _load_split(self, path: Path, split: str, limit: Optional[int]) -> List[TaskItem]:
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found — build the task files with crosspl_env/scripts/setup_all.sh"
            )
        items: List[TaskItem] = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                tid = str(row["id"])
                self._asserts_by_id[tid] = row["assert_test"]
                if split == "train" and self.drop_excluded_train and tid in EXCLUDED_TRAIN_IDS:
                    continue
                items.append(
                    TaskItem(
                        task_item_id=f"crosspl:ffi:{split}:{tid}",
                        problem=row["problem"],
                        all_valid_outputs={"tid": tid},
                        metadata={
                            "source_id": tid,
                            "dataset": "crosspl_ffi_clean",
                            "split": split,
                            "gsl_families": row.get("gsl_families", []),
                        },
                    )
                )
        if limit is not None:
            items = items[:limit]
        return items

    def load_train_data(self) -> List[TaskItem]:
        return self._load_split(self.train_data_path, "train", self.num_train_items)

    def load_eval_data(self) -> List[TaskItem]:
        return self._load_split(self.eval_data_path, "eval", self.num_eval_items)
