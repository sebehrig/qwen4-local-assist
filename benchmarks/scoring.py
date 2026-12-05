"""Score synthetic outputs. Execute generated Python only in the test sandbox."""

import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from qwen_assist.workspace import GIT_ARGS, GIT_ENV, Workspace
from benchmarks.workloads import INVOICE_EXPECTED, RETRY_FILE, RETRY_SOURCE


def score_invoice(answer):
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", answer.strip(),
                          flags=re.DOTALL | re.IGNORECASE)
    result = {"passed": False, "cases_passed": 0, "cases_total": len(INVOICE_EXPECTED),
              "field_matches": 0, "format": "invalid"}
    payload = fenced[1] if fenced else answer
    if not payload.lstrip().startswith("{"):
        return result
    try:
        actual = json.loads(payload, object_pairs_hook=list)
    except ValueError:
        return result
    fields = dict(actual)
    result["field_matches"] = sum(fields.get(key) == value for key, value in INVOICE_EXPECTED.items())
    if fenced:
        result["format"] = "fenced-json"
        return result
    result.update(format="json", cases_passed=result["field_matches"])
    result["passed"] = len(fields) == len(actual) == result["field_matches"] == len(INVOICE_EXPECTED)
    return result


RETRY_CHECKS = (
    (429, 2, " 0007 ", 7),
    (429, 2, "00007", 7),
    (429, 2, "0" * 5000 + "7", 7),
    (503, 2, "0", 0),
    (503, 2, "0" * 5000, 0),
    (500, 2, "7", 8),
    (503, 2, None, 8),
    (503, 2, "", 8),
    (503, 2, "garbage", 8),
    (503, 2, "+7", 8),
    (503, 2, "-1", 8),
    (503, 2, "1.5", 8),
    (503, 2, "７", 8),
    (503, 2, "9999", 300),
    (503, 2, "9" * 5000, 300),
    (503, 2, "Fri, 04 Dec 2026 12:00:02 GMT", 2),
    (503, 2, "Fri, 04 Dec 2026 11:59:59 GMT", 0),
    (503, 2, "Fri, 04 Dec 2026 12:30:00 GMT", 300),
    (503, 2, "Fri, 04 Dec 2026 12:00:02", 8),
    (500, 300, None, 300),
)

RETRY_TEST = """import datetime as dt
import json

from relayworks.delivery.retry import retry_delay

now = dt.datetime(2026, 12, 4, 12, 0, 0, 250000, tzinfo=dt.timezone.utc)
passed = []
for status, attempt, header, expected in checks:
    try:
        actual = retry_delay(status, attempt, header, now)
        passed.append(type(actual) is int and actual == expected)
    except Exception:
        passed.append(False)
print(json.dumps(passed))
"""


def sandbox_preflight():
    with TemporaryDirectory(prefix="qwen-benchmark-check-") as directory:
        result = Workspace(Path(directory), ["/usr/bin/python3", "-c", "print('ready')"]).run_tests()
    if not result.get("ok") or result.get("stdout", "").strip() != "ready":
        raise RuntimeError("The benchmark's Python test sandbox could not start")


def score_retry(answer):
    fenced = re.fullmatch(r"```(?:diff|patch)?\s*\n(.*?)\n```", answer.strip(), flags=re.DOTALL)
    patch = fenced[1] + "\n" if fenced else answer.strip("\n") + "\n"
    score = {"passed": False, "patch_applies": False, "cases_passed": 0,
             "cases_total": len(RETRY_CHECKS)}
    if not patch.startswith(("--- ", "diff --git ")):
        return score
    with TemporaryDirectory(prefix="qwen-benchmark-grade-") as directory:
        root = Path(directory)
        path = root / RETRY_FILE
        path.parent.mkdir(parents=True)
        path.write_text(RETRY_SOURCE, encoding="utf-8")
        options = dict(input=patch.encode(), cwd=root, env=GIT_ENV, capture_output=True, timeout=10)
        numstat = subprocess.run([*GIT_ARGS, "apply", "--numstat", "-z"], **options)
        entries = numstat.stdout.rstrip(b"\0").split(b"\0")
        if numstat.returncode or len(entries) != 1 or entries[0].split(b"\t")[2:] != [RETRY_FILE.encode()]:
            return score
        applied = subprocess.run([*GIT_ARGS, "apply", "--whitespace=nowarn"], **options)
        if applied.returncode or not path.is_file() or path.is_symlink():
            return score
        score["patch_applies"] = True
        (root / "check.py").write_text(f"checks = {RETRY_CHECKS!r}\n{RETRY_TEST}", encoding="utf-8")
        result = Workspace(root, ["/usr/bin/python3", "check.py"]).run_tests()
    if result.get("ok"):
        try:
            checks = json.loads(result["stdout"])
        except ValueError:
            return score
        if isinstance(checks, list) and len(checks) == len(RETRY_CHECKS) and all(
            isinstance(case, bool) for case in checks
        ):
            score.update(passed=all(checks), cases_passed=sum(checks))
    elif result.get("stderr", "").startswith("bwrap:"):
        raise RuntimeError("The benchmark's Python test sandbox failed")
    return score
