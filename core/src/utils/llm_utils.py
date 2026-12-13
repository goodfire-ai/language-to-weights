from __future__ import annotations

import threading
import time
from typing import Any, Callable


API_RETRY_PHASES = ("train", "eval")
API_RETRY_STATS_LOCK = threading.Lock()
DEFAULT_API_RETRY_DELAY_SECONDS = 10
FINAL_API_RETRY_DELAY_SECONDS = 60


def _new_api_retry_phase_stats() -> dict[str, int]:
    return {
        "calls_started": 0,
        "attempts_total": 0,
        "failed_attempts": 0,
        "successful_calls": 0,
        "successful_calls_after_retry": 0,
        "terminal_failures": 0,
        "extended_retry_calls": 0,
        "max_attempts_seen": 0,
    }


API_RETRY_STATS = {phase: _new_api_retry_phase_stats() for phase in API_RETRY_PHASES}


def _retry_wait_seconds(attempt: int, max_retries: int, retry_delay: int) -> int:
    if attempt + 1 == max_retries:
        return FINAL_API_RETRY_DELAY_SECONDS
    return int(retry_delay)


def _record_api_call_started(phase: str) -> None:
    with API_RETRY_STATS_LOCK:
        API_RETRY_STATS[phase]["calls_started"] += 1


def _record_api_attempt_failure(phase: str, attempt: int) -> dict[str, int]:
    with API_RETRY_STATS_LOCK:
        stats = API_RETRY_STATS[phase]
        stats["attempts_total"] += 1
        stats["failed_attempts"] += 1
        stats["max_attempts_seen"] = max(stats["max_attempts_seen"], int(attempt))
        return dict(stats)


def _record_api_call_success(phase: str, attempt: int) -> dict[str, int]:
    with API_RETRY_STATS_LOCK:
        stats = API_RETRY_STATS[phase]
        stats["attempts_total"] += 1
        stats["successful_calls"] += 1
        if attempt > 1:
            stats["successful_calls_after_retry"] += 1
        stats["max_attempts_seen"] = max(stats["max_attempts_seen"], int(attempt))
        return dict(stats)


def _record_api_call_terminal_failure(phase: str, attempt: int) -> dict[str, int]:
    with API_RETRY_STATS_LOCK:
        stats = API_RETRY_STATS[phase]
        stats["terminal_failures"] += 1
        stats["max_attempts_seen"] = max(stats["max_attempts_seen"], int(attempt))
        return dict(stats)


def _record_api_extended_retry_entry(phase: str, attempt: int) -> dict[str, int]:
    with API_RETRY_STATS_LOCK:
        stats = API_RETRY_STATS[phase]
        stats["extended_retry_calls"] += 1
        stats["max_attempts_seen"] = max(stats["max_attempts_seen"], int(attempt))
        return dict(stats)


def _snapshot_api_retry_stats() -> dict[str, dict[str, int]]:
    with API_RETRY_STATS_LOCK:
        return {phase: dict(stats) for phase, stats in API_RETRY_STATS.items()}


def _format_api_retry_stats_line(label: str, stats: dict[str, int]) -> str:
    return (
        f"{label} API retries: calls_started={stats['calls_started']}, "
        f"attempts_total={stats['attempts_total']}, "
        f"failed_attempts={stats['failed_attempts']}, "
        f"successful_calls={stats['successful_calls']}, "
        f"successful_after_retry={stats['successful_calls_after_retry']}, "
        f"terminal_failures={stats['terminal_failures']}, "
        f"extended_retry_calls={stats['extended_retry_calls']}, "
        f"max_attempts_seen={stats['max_attempts_seen']}"
    )


def _print_api_retry_stats_summary() -> None:
    snapshot = _snapshot_api_retry_stats()
    print(_format_api_retry_stats_line("Train", snapshot["train"]))
    print(_format_api_retry_stats_line("Eval", snapshot["eval"]))


def call_with_retries(
    generate_fn,
    max_retries=3,
    retry_delay=DEFAULT_API_RETRY_DELAY_SECONDS,
    phase="train",
    extended_retries=0,
    extended_backoff_multiplier=1.5,
    extended_max_delay=FINAL_API_RETRY_DELAY_SECONDS,
    **kwargs,
):
    max_retries = min(max_retries, 10)
    extended_retries = max(0, int(extended_retries))
    retry_prefix = "[EVAL Retry]" if phase == "eval" else "[Retry]"
    error_prefix = "[EVAL ERROR]" if phase == "eval" else "[ERROR]"
    failed_attempts_key = f"{phase}_failed_attempts_total"
    terminal_failures_key = f"{phase}_terminal_failures_total"
    extended_retry_key = f"{phase}_extended_retry_calls_total"
    last_err = None
    _record_api_call_started(phase)
    for attempt in range(1, max_retries + 1):
        print(f"        ..........API call {attempt}/{max_retries}")
        start = time.time()
        try:
            result = generate_fn(**kwargs)
            if result is None:
                raise ValueError("API returned None content - treating as error")
            _record_api_call_success(phase, attempt)
            print(f"        ..........API call succeeded in {time.time() - start:.2f}s")
            return result
        except Exception as exc:
            last_err = exc
            failure_stats = _record_api_attempt_failure(phase, attempt)
            elapsed = time.time() - start
            print(
                f"{retry_prefix} Attempt {attempt} failed after {elapsed:.2f}s: {exc} "
                f"[{failed_attempts_key}={failure_stats['failed_attempts']}]"
            )
            if attempt < max_retries:
                wait_seconds = _retry_wait_seconds(attempt, max_retries, retry_delay)
                print(f"{retry_prefix} Waiting {wait_seconds}s before retrying...")
                time.sleep(wait_seconds)

    print(f"{error_prefix} All {max_retries} retries failed. Last error: {last_err}")
    if extended_retries <= 0:
        if phase != "train":
            terminal_stats = _record_api_call_terminal_failure(phase, max_retries)
            print(
                f"{error_prefix} Returning None to indicate API failure... "
                f"[{terminal_failures_key}={terminal_stats['terminal_failures']}]"
            )
            return None
        extended_stats = _record_api_extended_retry_entry(phase, max_retries)
        print(
            f"{error_prefix} Continuing to retry with exponential backoff until success... "
            f"[{extended_retry_key}={extended_stats['extended_retry_calls']}]"
        )
        extended_wait_seconds = float(retry_delay)
        extra_attempt = 0
        while True:
            extra_attempt += 1
            attempt = max_retries + extra_attempt
            extended_wait_seconds = min(
                float(extended_max_delay),
                extended_wait_seconds * float(extended_backoff_multiplier),
            )
            print(f"        ..........API call {attempt} (extended retry)")
            start = time.time()
            try:
                result = generate_fn(**kwargs)
                if result is None:
                    raise ValueError("API returned None content - treating as error")
                _record_api_call_success(phase, attempt)
                print(f"        ..........API call succeeded in {time.time() - start:.2f}s")
                return result
            except Exception as exc:
                last_err = exc
                failure_stats = _record_api_attempt_failure(phase, attempt)
                elapsed = time.time() - start
                print(
                    f"{retry_prefix} Attempt {attempt} failed after {elapsed:.2f}s: {exc} "
                    f"[{failed_attempts_key}={failure_stats['failed_attempts']}]"
                )
                print(f"{retry_prefix} Waiting {extended_wait_seconds:.1f}s before retrying...")
                time.sleep(extended_wait_seconds)

    extended_stats = _record_api_extended_retry_entry(phase, max_retries)
    print(
        f"{error_prefix} Continuing with exponential backoff for {extended_retries} "
        f"extra attempt(s)... [{extended_retry_key}={extended_stats['extended_retry_calls']}]"
    )
    extended_wait_seconds = float(retry_delay)
    for extra_attempt in range(1, extended_retries + 1):
        attempt = max_retries + extra_attempt
        extended_wait_seconds = min(
            float(extended_max_delay),
            extended_wait_seconds * float(extended_backoff_multiplier),
        )
        print(
            "        ..........API call "
            f"{attempt} (extended retry {extra_attempt}/{extended_retries})"
        )
        start = time.time()
        try:
            result = generate_fn(**kwargs)
            if result is None:
                raise ValueError("API returned None content - treating as error")
            _record_api_call_success(phase, attempt)
            print(f"        ..........API call succeeded in {time.time() - start:.2f}s")
            return result
        except Exception as exc:
            last_err = exc
            failure_stats = _record_api_attempt_failure(phase, attempt)
            elapsed = time.time() - start
            print(
                f"{retry_prefix} Attempt {attempt} failed after {elapsed:.2f}s: {exc} "
                f"[{failed_attempts_key}={failure_stats['failed_attempts']}]"
            )
            if extra_attempt < extended_retries:
                print(f"{retry_prefix} Waiting {extended_wait_seconds:.1f}s before retrying...")
                time.sleep(extended_wait_seconds)

    if phase == "train":
        print(
            f"{error_prefix} Continuing to retry with exponential backoff until success... "
            f"[{extended_retry_key}={extended_stats['extended_retry_calls']}]"
        )
        while True:
            extra_attempt += 1
            attempt = max_retries + extra_attempt
            extended_wait_seconds = min(
                float(extended_max_delay),
                extended_wait_seconds * float(extended_backoff_multiplier),
            )
            print(f"        ..........API call {attempt} (extended retry)")
            start = time.time()
            try:
                result = generate_fn(**kwargs)
                if result is None:
                    raise ValueError("API returned None content - treating as error")
                _record_api_call_success(phase, attempt)
                print(f"        ..........API call succeeded in {time.time() - start:.2f}s")
                return result
            except Exception as exc:
                last_err = exc
                failure_stats = _record_api_attempt_failure(phase, attempt)
                elapsed = time.time() - start
                print(
                    f"{retry_prefix} Attempt {attempt} failed after {elapsed:.2f}s: {exc} "
                    f"[{failed_attempts_key}={failure_stats['failed_attempts']}]"
                )
                print(f"{retry_prefix} Waiting {extended_wait_seconds:.1f}s before retrying...")
                time.sleep(extended_wait_seconds)

    terminal_stats = _record_api_call_terminal_failure(
        phase,
        max_retries + extended_retries,
    )
    print(
        f"{error_prefix} Returning None to indicate API failure after extended retries... "
        f"[{terminal_failures_key}={terminal_stats['terminal_failures']}]"
    )
    return None


def _call_api_with_phase_retries(
    args,
    generate_fn: Callable[..., Any],
    *,
    phase: str,
    max_retries: int,
    retry_delay: int,
    **call_kwargs,
):
    return call_with_retries(
        generate_fn,
        max_retries=max_retries,
        retry_delay=retry_delay,
        phase=phase,
        extended_retries=(args.train_extended_api_retries if phase == "train" else 0),
        extended_backoff_multiplier=args.train_extended_api_backoff_multiplier,
        extended_max_delay=args.train_extended_api_max_delay,
        **call_kwargs,
    )


def call_with_retries_eval(generate_fn, max_retries=10, retry_delay=10, **kwargs):
    phase = "eval"
    last_err = None
    attempt = 0
    _record_api_call_started(phase)
    while attempt < max_retries:
        attempt += 1
        print(f"        ..........EVAL API call {attempt}/{max_retries}")
        start = time.time()
        try:
            result = generate_fn(**kwargs)
            if result is None:
                raise ValueError("API returned None content - treating as error")
            _record_api_call_success(phase, attempt)
            print(f"        ..........EVAL API call succeeded in {time.time() - start:.2f}s")
            return result
        except Exception as exc:
            last_err = exc
            failure_stats = _record_api_attempt_failure(phase, attempt)
            elapsed = time.time() - start
            print(
                f"[EVAL Retry] Attempt {attempt} failed after {elapsed:.2f}s: {exc} "
                f"[eval_failed_attempts_total={failure_stats['failed_attempts']}]"
            )
            if attempt < max_retries:
                wait_seconds = _retry_wait_seconds(attempt, max_retries, retry_delay)
                print(f"[EVAL Retry] Waiting {wait_seconds}s before retrying...")
                time.sleep(wait_seconds)

    print(f"[EVAL ERROR] All {max_retries} retries failed. Last error: {last_err}")
    extended_stats = _record_api_extended_retry_entry(phase, attempt)
    print(
        "[EVAL ERROR] Continuing to retry with exponential backoff... "
        f"[eval_extended_retry_calls_total={extended_stats['extended_retry_calls']}]"
    )
    while True:
        attempt += 1
        retry_delay = min(60, retry_delay * 1.5)
        print(f"        ..........EVAL API call {attempt} (extended retry)")
        start = time.time()
        try:
            result = generate_fn(**kwargs)
            if result is None:
                raise ValueError("API returned None content - treating as error")
            _record_api_call_success(phase, attempt)
            print(f"        ..........EVAL API call succeeded in {time.time() - start:.2f}s")
            return result
        except Exception as exc:
            last_err = exc
            failure_stats = _record_api_attempt_failure(phase, attempt)
            elapsed = time.time() - start
            print(
                f"[EVAL Retry] Attempt {attempt} failed after {elapsed:.2f}s: {exc} "
                f"[eval_failed_attempts_total={failure_stats['failed_attempts']}]"
            )
            print(f"[EVAL Retry] Waiting {retry_delay:.1f}s before retrying...")
            time.sleep(retry_delay)


__all__ = [
    "DEFAULT_API_RETRY_DELAY_SECONDS",
    "_call_api_with_phase_retries",
    "_print_api_retry_stats_summary",
    "call_with_retries",
    "call_with_retries_eval",
]
