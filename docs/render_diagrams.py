#!/usr/bin/env python3

"""
Author: Rajib Dash
Renders the Mermaid diagrams of the Markdown documentation to PNG images.

Why: GitHub draws Mermaid diagrams itself, but many Markdown viewers (the VS Code
preview without an extension, PDF converters, plain file viewers) show only the diagram
source. With an image next to every diagram, the documentation is readable everywhere.

What it does, for README.md and every Markdown file in docs/:

    1. finds every ```mermaid block;
    2. renders it to docs/diagrams/<document>-<number>.png with the Mermaid command
       line tool;
    3. rewrites the document so that the image is shown and the Mermaid source is kept
       in a collapsible "Diagram source" block below it.

Running it again after editing a diagram source refreshes the image; the rewrite is
idempotent.

Usage (from the repository root):

    npm install -g @mermaid-js/mermaid-cli      # once; provides the command `mmdc`
    python docs/render_diagrams.py

If the tool is not on the PATH, give the command in the environment variable MMDC,
e.g.  MMDC="node /path/to/mermaid-cli/src/cli.js" python docs/render_diagrams.py
"""

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DIAGRAMS = DOCS / "diagrams"

SUMMARY = "Diagram source (Mermaid)"
# A rendered diagram in a document: the image, then the source in a collapsible block
WRAPPED = re.compile(
    r"!\[[^\]]*\]\([^)]*diagrams/[a-z0-9-]+\.png\)\n\n"
    r"<details>\n<summary>" + re.escape(SUMMARY) + r"</summary>\n\n"
    r"(```mermaid\n.*?\n```)\n\n</details>",
    re.DOTALL
)
# An image that was placed by hand directly after a diagram source
LOOSE_IMAGE = re.compile(r"(```mermaid\n.*?\n```)\n\n!\[[^\]]*\]\([^)]*diagrams/[a-z0-9-]+\.png\)", re.DOTALL)
MERMAID_BLOCK = re.compile(r"```mermaid\n(.*?)\n```", re.DOTALL)
HEADING = re.compile(r"^#{1,6} +(.+?)\s*$", re.MULTILINE)

# Rendering settings chosen for legibility: large font, no shrinking to the page width
MERMAID_CONFIG = {
    "theme": "default",
    "themeVariables": {"fontSize": "17px", "fontFamily": "Helvetica, Arial, sans-serif"},
    "flowchart": {"useMaxWidth": False, "htmlLabels": True, "nodeSpacing": 45, "rankSpacing": 55},
    "sequence": {"useMaxWidth": False, "wrap": True, "width": 165},
    "state": {"useMaxWidth": False},
    "class": {"useMaxWidth": False}
}


def mmdc_command() -> List[str]:
    """Returns the command that starts the Mermaid command line tool."""
    return shlex.split(os.environ.get("MMDC", "mmdc"))


def unwrap(text: str) -> str:
    """Returns the document with every rendered diagram reduced to its Mermaid source."""
    text = WRAPPED.sub(lambda match: match.group(1), text)
    return LOOSE_IMAGE.sub(lambda match: match.group(1), text)


def caption_for(text: str, position: int) -> str:
    """Returns the caption of a diagram: the text of the nearest heading above it."""
    headings = [match.group(1) for match in HEADING.finditer(text[:position])]
    caption = headings[-1] if headings else "Diagram"
    return re.sub(r"[\[\]`*]", "", caption)


def render(source: str, target: Path, config_path: Path) -> None:
    """
    Renders one Mermaid diagram to a PNG file.

    Args:
        source: the Mermaid source of the diagram.
        target: the image file to write.
        config_path: the Mermaid configuration file.

    Raises:
        SystemExit: the Mermaid tool reported an error, e.g. a syntax error in the diagram.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".mmd", delete=False, encoding="utf-8") as source_file:
        source_file.write(source + "\n")
    try:
        result = subprocess.run(
            [*mmdc_command(), "-i", source_file.name, "-o", str(target), "-c", str(config_path),
             "-b", "white", "-s", "2", "-q"],
            capture_output=True, text=True
        )
    finally:
        os.unlink(source_file.name)
    if result.returncode != 0 or not target.exists():
        raise SystemExit(f"Rendering {target.name} failed:\n{result.stdout}{result.stderr}")


def process(document: Path, config_path: Path) -> Tuple[int, List[str]]:
    """
    Renders all diagrams of one Markdown document and rewrites the document.

    Args:
        document: the Markdown file.
        config_path: the Mermaid configuration file.

    Returns:
        The number of diagrams and the names of the image files written.
    """
    text = unwrap(document.read_text(encoding="utf-8"))
    slug = re.sub(r"[^a-z0-9]+", "-", document.stem.lower()).strip("-")
    image_folder = os.path.relpath(DIAGRAMS, document.parent).replace(os.sep, "/")
    images: List[str] = []

    def replace(match: re.Match) -> str:
        """Renders one diagram and returns its image followed by the collapsible source."""
        name = f"{slug}-{len(images) + 1:02d}.png"
        render(match.group(1), DIAGRAMS / name, config_path)
        images.append(name)
        caption = caption_for(text, match.start())
        return (
            f"![{caption}]({image_folder}/{name})\n\n"
            f"<details>\n<summary>{SUMMARY}</summary>\n\n{match.group(0)}\n\n</details>"
        )

    new_text = MERMAID_BLOCK.sub(replace, text)
    if images:
        document.write_text(new_text, encoding="utf-8")
    return len(images), images


def main() -> int:
    """
    Renders the diagrams of README.md and of every Markdown file in docs/, and removes
    images in docs/diagrams/ that no document uses any more.

    Returns:
        0 on success.
    """
    DIAGRAMS.mkdir(exist_ok=True)
    documents = [ROOT / "README.md", *sorted(DOCS.glob("*.md"))]
    written: List[str] = []
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as config_file:
        json.dump(MERMAID_CONFIG, config_file)
    try:
        for document in documents:
            count, images = process(document, Path(config_file.name))
            written.extend(images)
            if count:
                print(f"{document.relative_to(ROOT)}: {count} diagram(s)")
    finally:
        os.unlink(config_file.name)

    for stale in sorted(DIAGRAMS.glob("*.png")):
        if stale.name not in written:
            stale.unlink()
            print(f"removed unused image {stale.name}")
    print(f"{len(written)} image(s) in {DIAGRAMS.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
