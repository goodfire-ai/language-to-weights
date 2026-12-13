from __future__ import annotations

from importlib import import_module


_LAZY_EXPORTS = {
    "MatchstickTask": ("matchstick_task", "MatchstickTask"),
    "CountdownTask": ("countdown_task", "CountdownTask"),
    "MathgapTask": ("mathgap_task", "MathgapTask"),
    "Chess960Task": ("chess960_task", "Chess960Task"),
    "EnigmataTask": ("enigmata_task", "EnigmataTask"),
    "MathConstructTask": ("mathconstruct_task", "MathConstructTask"),
    "CrossPLTask": ("crosspl_task", "CrossPLTask"),
    "CrossPLV2Task": ("crosspl_v2_task", "CrossPLV2Task"),
}

__all__ = [*_LAZY_EXPORTS.keys(), "get_task"]


def _load_symbol(export_name: str):
    module_name, symbol_name = _LAZY_EXPORTS[export_name]
    module = import_module(f".{module_name}", __name__)
    return getattr(module, symbol_name)


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        return _load_symbol(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def get_task(name: str, **kwargs):
    if name == "matchstick":
        MatchstickTask = _load_symbol("MatchstickTask")
        return MatchstickTask(
            dataset=kwargs.get("matchstick_dataset", "default"),
            num_train_items=kwargs.get("num_train_items"),
            num_eval_items=kwargs.get("num_eval_items"),
            mode=kwargs.get("matchstick_mode", "default"),
            eval_file=kwargs.get("matchstick_eval_file"),
        )

    if name == "countdown":
        CountdownTask = _load_symbol("CountdownTask")
        return CountdownTask(
            num_train_items=kwargs.get("num_train_items"),
            num_eval_items=kwargs.get("num_eval_items"),
            mode=kwargs.get("countdown_mode", "v1-n6mul"),
            train_file=kwargs.get("countdown_train_file"),
            eval_file=kwargs.get("countdown_eval_file"),
        )

    if name == "chess960":
        # Self-mined post-cutoff Chess960 puzzles.
        Chess960Task = _load_symbol("Chess960Task")
        return Chess960Task(
            num_train_items=kwargs.get("num_train_items"),
            num_eval_items=kwargs.get("num_eval_items"),
            train_file=kwargs.get("chess960_train_file"),
            eval_file=kwargs.get("chess960_eval_file"),
        )

    if name == "mathconstruct":
        # MathConstruct constructions, verified by the benchmark's own checkers in an isolated
        # Python 3.12 environment.
        MathConstructTask = _load_symbol("MathConstructTask")
        return MathConstructTask(
            num_train_items=kwargs.get("num_train_items"),
            num_eval_items=kwargs.get("num_eval_items"),
            train_file=kwargs.get("mathconstruct_train_file"),
            eval_file=kwargs.get("mathconstruct_eval_file"),
            grade_timeout_s=kwargs.get("mathconstruct_grade_timeout_s") or 90,
        )

    if name == "enigmata":
        # Enigmata puzzles. Subtask + frozen split files via
        # --enigmata-task/--enigmata-train-file/--enigmata-eval-file.
        EnigmataTask = _load_symbol("EnigmataTask")
        return EnigmataTask(
            subtask=kwargs["enigmata_task"],
            num_train_items=kwargs.get("num_train_items"),
            num_eval_items=kwargs.get("num_eval_items"),
            train_file=kwargs.get("enigmata_train_file"),
            eval_file=kwargs.get("enigmata_eval_file"),
        )

    if name == "mathgap":
        MathgapTask = _load_symbol("MathgapTask")
        return MathgapTask(
            num_train_items=kwargs.get("num_train_items"),
            num_eval_items=kwargs.get("num_eval_items"),
        )

    if name == "crosspl":
        # CrossPL FFI ctypes/GSL codegen, exec-verified with the benchmark's original
        # exit-code contract. Frozen 100/100 split = task defaults; file overrides via
        # --crosspl-train-file/--crosspl-eval-file.
        CrossPLTask = _load_symbol("CrossPLTask")
        return CrossPLTask(
            num_train_items=kwargs.get("num_train_items"),
            num_eval_items=kwargs.get("num_eval_items"),
            train_file=kwargs.get("crosspl_train_file"),
            eval_file=kwargs.get("crosspl_eval_file"),
            timeout_s=kwargs.get("crosspl_timeout_s") or 60,
            drop_excluded_train=kwargs.get("crosspl_drop_excluded_train", True),
        )

    if name == "crosspl_v2":
        # CrossPL with the stricter exit-code grader (crosspl_v2_task.py): same splits,
        # parser, timeouts and GSL; only early-exit programs change verdict.
        CrossPLV2Task = _load_symbol("CrossPLV2Task")
        return CrossPLV2Task(
            num_train_items=kwargs.get("num_train_items"),
            num_eval_items=kwargs.get("num_eval_items"),
            train_file=kwargs.get("crosspl_train_file"),
            eval_file=kwargs.get("crosspl_eval_file"),
            timeout_s=kwargs.get("crosspl_timeout_s") or 60,
            drop_excluded_train=kwargs.get("crosspl_drop_excluded_train", True),
        )

    raise ValueError(
        f"Task {name!r} is not included in this release. "
        "Supported tasks: matchstick, countdown, mathgap, chess960, enigmata, mathconstruct, "
        "crosspl, crosspl_v2."
    )
