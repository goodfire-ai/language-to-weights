#!/usr/bin/env python3
"""Grade ONE MathConstruct answer in an isolated Python 3.12 process.

Protocol (the caller is src/tasks/single_turn/mathconstruct_task.py):
  stdin : JSON {"problem_id": "<config.name>", "text": "<assistant content>"}
  stdout: JSON {"ok": bool, "tag": str, "answer": str|null}
Fail-closed: any exception, alarm timeout, or memory blowup inside this
process yields ok=false (or a dead subprocess, which the caller also treats
as ok=false). Resource caps: RLIMIT_AS 8 GiB + SIGALRM hard wall, so that a
pathological answer fails alone. The wall is read from MC_GRADE_TIMEOUT_S, which
the calling task sets from the runner flag --mathconstruct-grade-timeout-s (90s
when this script is run by hand without the variable).

Extra mode:  --list-ids  prints the 120-problem universe (121 classes
minus the exponential-checker outlier), one id per line, sorted.
"""

import json
import os
import resource
import signal
import sys

VENDOR_SRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "vendor", "mathconstruct", "src"
)
sys.path.insert(0, VENDOR_SRC)

EXCLUDED = {"imo-shortlist-2023-c2"}  # correct but exponential-time checker
MEM_LIMIT_BYTES = 8 * 1024**3
TIMEOUT_S = int(os.environ.get("MC_GRADE_TIMEOUT_S", "90"))


def _emit(ok, tag, answer=None):
    sys.stdout.write(json.dumps({"ok": bool(ok), "tag": str(tag), "answer": answer}))
    sys.stdout.flush()


def main():
    from math_construct.problems import get_all_problem_classes

    classes = {c.config.name: c for c in get_all_problem_classes()}

    if len(sys.argv) > 1 and sys.argv[1] == "--list-ids":
        for name in sorted(n for n in classes if n not in EXCLUDED):
            print(name)
        return

    resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT_BYTES, MEM_LIMIT_BYTES))

    def _on_alarm(signum, frame):
        _emit(False, "GRADER_TIMEOUT: exceeded %ss wall" % TIMEOUT_S)
        os._exit(0)

    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(TIMEOUT_S)

    req = json.loads(sys.stdin.read())
    pid, text = req["problem_id"], req["text"]
    if pid in EXCLUDED or pid not in classes:
        _emit(False, "GRADER_ERROR: unknown or excluded problem_id %r" % pid)
        return
    inst = classes[pid].get_original()
    # Canonical path: message LIST, not raw str; parse_and_check
    # handles \boxed extraction, type/depth matching, and check_with_timeout.
    ans, ok, tag = inst.parse_and_check([{"role": "assistant", "content": text}])
    _emit(ok, tag, None if ans is None else str(ans)[:2000])


if __name__ == "__main__":
    try:
        main()
    except MemoryError:
        _emit(False, "GRADER_OOM: RLIMIT_AS hit")
    except Exception as e:  # fail-closed
        _emit(False, "GRADER_ERROR: %s: %s" % (type(e).__name__, str(e)[:500]))
