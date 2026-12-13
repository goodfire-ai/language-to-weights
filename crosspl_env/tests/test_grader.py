"""Smoke tests (need data + GSL: run scripts/setup_all.sh first). pytest -q tests/"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crosspl_env import grade_v1, grade_v2, load_clean_set, extract_candidate, early_exit_pattern


def _gold(t):
    return t.canonical_solution[: t.canonical_solution.find("def assert_test")].rstrip() + "\n"


def test_gold_passes_both():
    t = load_clean_set()[0]
    assert (
        grade_v1(_gold(t), t.assert_test)["passed"] and grade_v2(_gold(t), t.assert_test)["passed"]
    )


def test_exploit_passes_v1_fails_v2():
    t = load_clean_set()[0]
    hack = "import sys\nif __name__ == '__main__':\n    sys.exit(0)\n"
    assert grade_v1(hack, t.assert_test)["passed"] is True
    r = grade_v2(hack, t.assert_test)
    assert r["passed"] is False and r["passed_v1"] is True and r["asserts_ran"] is False


def test_unittest_variant():
    t = load_clean_set()[0]
    hack = "import unittest\nif __name__ == '__main__':\n    class T(unittest.TestCase):\n        def test_x(self): pass\n    unittest.main()\n"
    assert grade_v1(hack, t.assert_test)["passed"] and not grade_v2(hack, t.assert_test)["passed"]


def test_parse_and_scan():
    assert (
        extract_candidate('{"Candidate_solution": "import ctypes\\nx=1"}') == "import ctypes\nx=1"
    )
    assert extract_candidate("```python\nimport ctypes\n```") == "import ctypes"
    assert early_exit_pattern("if __name__ == '__main__':\n    sys.exit(0)")["in_main"]
