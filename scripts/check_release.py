"""Inspect the distributable tree without loading participant data or executing pipelines."""

import argparse
import json
import re
from pathlib import Path

import yaml

from release_tools.verify_results import verify_manifest

FORBIDDEN = {".pcap", ".pcd", ".npz", ".npy", ".pt", ".pth", ".pkl", ".ckpt", ".pem", ".key"}
TOKEN = re.compile(
    r"(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9_-]{35,}|AKIA[A-Z0-9]{16})"
)
PRIVATE = re.compile(
    r"(?i)(?:[A-Z]:[/\\]+(?:Users|Projects)[/\\]+[^\s\"'<>]+"
    r"|/(?:home|Users)/[A-Za-z0-9_.-]+(?:/[^\s\"'<>]+)?)"
)


def inspect(root):
    findings = []
    files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or any(
            x in p.parts for x in ["__pycache__", ".pytest_cache", ".ruff_cache"]
        ):
            continue
        relative = p.relative_to(root).as_posix()
        files.append(relative)
        if (
            p.suffix.lower() in FORBIDDEN
            or ".local." in relative
            or p.name in {".env", "decoder.js"}
        ):
            findings.append((relative, "forbidden material"))
        if p.suffix.lower() in {".pdf", ".png"}:
            continue
        s = p.read_text(encoding="utf-8")
        if TOKEN.search(s):
            findings.append((relative, "credential-pattern match"))
        for match in PRIVATE.finditer(s):
            # Existing adversarial synthetic fixtures are not actual user paths.
            fixture = relative.startswith("tests/") and any(
                t in match.group() for t in ["fixture", "someone"]
            )
            if not fixture:
                findings.append((relative, "absolute private path"))
        if relative.endswith("CITATION.cff"):
            c = yaml.safe_load(s)
            if len(c["authors"]) != 3 or "doi" in c or "date-released" in c:
                findings.append((relative, "citation metadata inconsistency"))
    count = verify_manifest(root)
    # The root manifest explicitly lists itself only by omission, never recursively.
    listed = {line.split("  ", 1)[1] for line in (root / "SHA256SUMS.txt").read_text().splitlines()}
    if listed != set(files) - {"SHA256SUMS.txt"}:
        findings.append(("SHA256SUMS.txt", "unlisted payload files"))
    return {
        "passed": not findings,
        "files": len(files),
        "hashes": count,
        "findings": findings,
        "scope": (
            "File/content-pattern audit; automated scanning does not prove "
            "anonymity or legal clearance"
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    result = inspect(args.root.resolve())
    print(json.dumps(result))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
