#!/usr/bin/env python3

"""
Author: Rajib Dash
Builds the complete delivery of the Fault Handling Agent package into `dist/`.

Usage (from the repository root, with the development environment installed):

    python build_delivery.py                run the tests, then build everything
    python build_delivery.py --skip-tests   build without running the tests first

Steps:

    1. run the full test suite (`run_tests.py`), which refreshes `reports/`; the build
       stops if a test fails
    2. build the wheel and the source distribution (`python -m build`)
    3. assemble the delivery archive: packages, documentation, test reports and
       container files in one zip
    4. write the SHA-256 checksums of all delivered files

Result in `dist/`:

    fault_handling_agent_system-<version>-py3-none-any.whl   installable package
    fault_handling_agent_system-<version>.tar.gz             source distribution
    fault-handling-agent-system-<version>-delivery.zip       complete delivery archive
    SHA256SUMS.txt                                           checksums of the three files
"""

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
PROJECT = "fault-handling-agent-system"

# Files and folders of the repository that go into the delivery archive besides the packages
DELIVERY_FILES = ("README.md", "requirements.txt", "pyproject.toml", "Dockerfile", "docker-compose.yml", "run_tests.py")
DELIVERY_DOCS = (
    "*.md", "diagrams/*.png",
    "FH AI Agent Architecture and Application(ML Ops).pdf", "Alarm Raise-Cease and Reporting.pdf"
)
DELIVERY_REPORTS = ("*.md", "*.xml", "*.txt")


def package_version() -> str:
    """Reads the version of the package from `src/fault_handling_agent/__init__.py`."""
    init_file = (ROOT / "src" / "fault_handling_agent" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__ = "([^"]+)"', init_file, re.MULTILINE)
    if match is None:
        raise RuntimeError("__version__ not found in the package")
    return match.group(1)


def run(command: List[str]) -> None:
    """
    Runs a command in the repository root and stops the build if it fails.

    Raises:
        SystemExit: the command returned a non-zero exit code.
    """
    print(f"$ {' '.join(command)}")
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(f"Command failed with exit code {result.returncode}: {' '.join(command)}")


def build_packages() -> List[Path]:
    """
    Builds the wheel and the source distribution into an empty `dist/`.

    Returns:
        The two package files.
    """
    for folder in (DIST, ROOT / "build"):
        shutil.rmtree(folder, ignore_errors=True)
    run([sys.executable, "-m", "build"])
    shutil.rmtree(ROOT / "build", ignore_errors=True)
    return sorted(DIST.glob("*.whl")) + sorted(DIST.glob("*.tar.gz"))


def build_archive(version: str, packages: List[Path]) -> Path:
    """
    Assembles the delivery archive.

    Layout inside the zip (under the folder `fault-handling-agent-system-<version>/`):

        packages/   the wheel and the source distribution
        docs/       Markdown documentation, diagrams and the specification
        reports/    test report, JUnit and coverage results, test output
        README.md, requirements.txt, pyproject.toml, Dockerfile, docker-compose.yml, run_tests.py

    Args:
        version: the package version, used in the file and folder name.
        packages: the built package files.

    Returns:
        The path of the archive.
    """
    top = f"{PROJECT}-{version}"
    archive_path = DIST / f"{top}-delivery.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for package in packages:
            archive.write(package, f"{top}/packages/{package.name}")
        for name in DELIVERY_FILES:
            archive.write(ROOT / name, f"{top}/{name}")
        for pattern in DELIVERY_DOCS:
            for path in sorted((ROOT / "docs").glob(pattern)):
                archive.write(path, f"{top}/docs/{path.relative_to(ROOT / 'docs').as_posix()}")
        for pattern in DELIVERY_REPORTS:
            for path in sorted((ROOT / "reports").glob(pattern)):
                archive.write(path, f"{top}/reports/{path.name}")
    return archive_path


def write_checksums(files: List[Path]) -> Path:
    """
    Writes the SHA-256 checksum of every delivered file to `dist/SHA256SUMS.txt`, in
    the format understood by `shasum -a 256 -c` and `sha256sum -c`.
    """
    lines = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}" for path in files]
    checksum_path = DIST / "SHA256SUMS.txt"
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checksum_path


def main() -> int:
    """
    Builds the delivery.

    Returns:
        0 on success. A failing test or build step ends the script with an error.
    """
    parser = argparse.ArgumentParser(description="Build the delivery of the Fault Handling Agent package.")
    parser.add_argument("--skip-tests", action="store_true", help="do not run the test suite before building")
    args = parser.parse_args()

    version = package_version()
    print(f"Building the delivery of {PROJECT} {version}")
    if not args.skip_tests:
        run([sys.executable, "run_tests.py"])

    packages = build_packages()
    archive = build_archive(version, packages)
    checksums = write_checksums(packages + [archive])

    print("\nDelivery written to dist/:")
    for path in packages + [archive, checksums]:
        print(f"  {path.relative_to(ROOT)}  ({path.stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
