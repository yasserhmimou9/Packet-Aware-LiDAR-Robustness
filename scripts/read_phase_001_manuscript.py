"""Extract the unchanged manuscript locally with an available pypdf interpreter.

PDF tooling is supplied by the observed existing base/bundled environment, not a
new research dependency. Output text remains private and is never bundled for review.
"""

import importlib.metadata
import json
import sys
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    output = ROOT / "outputs/phase_001/sources/manuscript"
    output.mkdir(parents=True, exist_ok=True)
    reader = PdfReader(ROOT / "references/WorkLidar201.pdf")
    for index, page in enumerate(reader.pages, 1):
        (output / f"page_{index:02d}.txt").write_text(
            page.extract_text(extraction_mode="layout"), encoding="utf-8"
        )
    (output / "extraction_metadata.json").write_text(
        json.dumps(
            {
                "tool": "pypdf",
                "version": importlib.metadata.version("pypdf"),
                "python": sys.version,
                "pages": len(reader.pages),
                "output_scope": "Private local manuscript text; no original PDF mutation",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
