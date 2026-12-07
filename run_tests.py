#!/usr/bin/env python3

"""
Author: Rajib Dash
Runs the full verification suite of the Fault Handling Agent package and writes the
test reports into the folder `reports/`.

Usage (from the repository root, with the development environment installed):

    python run_tests.py              run every test
    python run_tests.py -k filter    pass further options on to pytest

Reports written:

    reports/TEST_REPORT.md    readable summary: result per test module, coverage per
                              source module, and the environment the tests ran in
    reports/junit.xml         the result of every test case in JUnit XML format, for
                              CI systems and test management tools
    reports/coverage.xml      line coverage of the package in Cobertura XML format
    reports/test_output.txt   the complete console output of the test run

The exit code is that of pytest: 0 if every test passed.
"""

import datetime
import importlib.metadata
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
PACKAGE = "fault_handling_agent"
# Packages whose versions are listed in the report
ENVIRONMENT_PACKAGES = ("numpy", "pandas", "scikit-learn", "torch", "fastapi", "redis", "pydantic", "pytest")


def run_pytest(extra_args: List[str]) -> subprocess.CompletedProcess:
    """
    Runs pytest on the test suite with JUnit and coverage reporting.

    Args:
        extra_args: further command line options for pytest.

    Returns:
        The finished pytest process, with its console output captured.
    """
    command = [
        sys.executable, "-m", "pytest", "-v",
        f"--junitxml={REPORTS / 'junit.xml'}",
        f"--cov={PACKAGE}",
        "--cov-report=term",
        f"--cov-report=xml:{REPORTS / 'coverage.xml'}",
        *extra_args
    ]
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True)


def make_portable(path: Path) -> None:
    """
    Removes machine specific details from a report file, so that the committed reports
    do not depend on where they were produced: the absolute path of the repository
    becomes "." and the host name is dropped from the JUnit report.
    """
    text = path.read_text(encoding="utf-8").replace(str(ROOT), ".")
    if path.name == "junit.xml":
        root = ET.fromstring(text)
        for suite in root.iter("testsuite"):
            suite.set("hostname", "")
        text = ET.tostring(root, encoding="unicode")
    path.write_text(text, encoding="utf-8")


def summarize_junit(path: Path) -> Dict[str, Dict[str, float]]:
    """
    Reads the JUnit report.

    Returns:
        Per test module (and under the key "TOTAL"): the number of tests, failures,
        errors and skipped tests, and the run time in seconds.
    """
    summary: Dict[str, Dict[str, float]] = defaultdict(
        lambda: {"tests": 0, "failures": 0, "errors": 0, "skipped": 0, "time": 0.0}
    )
    for case in ET.parse(path).getroot().iter("testcase"):
        module = case.get("classname", "").split(".")[-1]
        for key in (module, "TOTAL"):
            summary[key]["tests"] += 1
            summary[key]["time"] += float(case.get("time", 0.0))
            summary[key]["failures"] += len(case.findall("failure"))
            summary[key]["errors"] += len(case.findall("error"))
            summary[key]["skipped"] += len(case.findall("skipped"))
    return summary


def summarize_coverage(path: Path) -> Dict[str, float]:
    """
    Reads the coverage report.

    Returns:
        The line coverage in percent per source file, and under the key "TOTAL".
    """
    root = ET.parse(path).getroot()
    coverage = {"TOTAL": float(root.get("line-rate", 0.0)) * 100.0}
    for source_file in root.iter("class"):
        coverage[source_file.get("filename", "")] = float(source_file.get("line-rate", 0.0)) * 100.0
    return coverage


def package_version(name: str) -> str:
    """Returns the installed version of a package, or "not installed"."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def write_summary(exit_code: int) -> Optional[Path]:
    """
    Writes reports/TEST_REPORT.md from the JUnit and coverage reports.

    Args:
        exit_code: the exit code of pytest.

    Returns:
        The path of the summary, or None if pytest did not produce a JUnit report.
    """
    junit_path, coverage_path = REPORTS / "junit.xml", REPORTS / "coverage.xml"
    if not junit_path.exists():
        return None
    tests = summarize_junit(junit_path)
    total = tests.pop("TOTAL")
    passed = total["tests"] - total["failures"] - total["errors"] - total["skipped"]
    verdict = "PASSED" if exit_code == 0 else "FAILED"

    lines = [
        "# Test Report",
        "",
        f"**Result: {verdict}** - {int(passed)} of {int(total['tests'])} tests passed, "
        f"{int(total['failures'])} failed, {int(total['errors'])} errors, {int(total['skipped'])} skipped "
        f"({total['time']:.1f} s).",
        "",
        f"Generated by `python run_tests.py` on {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M} UTC.",
        "",
        "## Results per test module",
        "",
        "| Test module | Tests | Passed | Failed | Errors | Skipped | Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for module, counts in sorted(tests.items()):
        module_passed = counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"]
        lines.append(
            f"| `{module}` | {int(counts['tests'])} | {int(module_passed)} | {int(counts['failures'])} "
            f"| {int(counts['errors'])} | {int(counts['skipped'])} | {counts['time']:.2f} |"
        )

    if coverage_path.exists():
        coverage = summarize_coverage(coverage_path)
        lines += [
            "",
            "## Line coverage per source module",
            "",
            f"Total line coverage of `{PACKAGE}`: **{coverage.pop('TOTAL'):.1f} %**",
            "",
            "| Source module | Line coverage |",
            "|---|---:|",
        ]
        lines += [f"| `{filename}` | {percent:.1f} % |" for filename, percent in sorted(coverage.items())]

    lines += [
        "",
        "## Environment",
        "",
        "| Component | Version |",
        "|---|---|",
        f"| Python | {platform.python_version()} ({platform.system()} {platform.machine()}) |",
        f"| fault-handling-agent-system | {package_version('fault-handling-agent-system')} |",
    ]
    lines += [f"| {name} | {package_version(name)} |" for name in ENVIRONMENT_PACKAGES]
    lines += [
        "",
        "## Files in this folder",
        "",
        "| File | Content |",
        "|---|---|",
        "| `TEST_REPORT.md` | this summary |",
        "| `junit.xml` | result of every test case (JUnit XML) |",
        "| `coverage.xml` | line coverage (Cobertura XML) |",
        "| `test_output.txt` | complete console output of the test run |",
        "",
    ]
    summary_path = REPORTS / "TEST_REPORT.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path


def main(argv: Optional[List[str]] = None) -> int:
    """
    Runs the tests and writes all reports.

    Args:
        argv: further command line options for pytest (defaults to the options given
            on the command line).

    Returns:
        The exit code of pytest (0 if every test passed).
    """
    extra_args = list(sys.argv[1:] if argv is None else argv)
    REPORTS.mkdir(exist_ok=True)
    result = run_pytest(extra_args)

    (REPORTS / "test_output.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
    for name in ("test_output.txt", "junit.xml", "coverage.xml"):
        if (REPORTS / name).exists():
            make_portable(REPORTS / name)
    summary_path = write_summary(result.returncode)

    print(result.stdout[-1500:])
    if summary_path is not None:
        print(f"Reports written to {REPORTS.relative_to(ROOT)}/ (summary: {summary_path.relative_to(ROOT)})")
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
