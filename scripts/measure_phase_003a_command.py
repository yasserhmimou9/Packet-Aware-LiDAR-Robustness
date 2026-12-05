"""Measure the executing Python payload,not the Windows virtualenv launcher.

Ruff uses a descendant native executable;its CPU/memory remain unmeasured here.
Only explicit first-party script/standard module entry points are accepted.
"""

import argparse
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

from finalize_phase_003a import process_resources

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurement", type=Path, required=True)
    parser.add_argument("entry")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    destination = args.measurement.resolve()
    if not destination.is_relative_to(ROOT / "outputs/phase_003a"):
        raise ValueError("Resource sidecar must stay in local phase outputs")
    if args.entry not in {"pytest", "ruff", "scripts/run_phase_003a.py"}:
        raise ValueError("Unapproved measurement entry point")
    sys.argv = [args.entry, *args.arguments]
    try:
        if args.entry.endswith(".py"):
            runpy.run_path(str(ROOT / args.entry), run_name="__main__")
        else:
            runpy.run_module(args.entry, run_name="__main__", alter_sys=True)
    finally:
        measured = process_resources(SimpleNamespace(_handle=-1))
        measured["measurement_note"] = "Actual Python payload via current process pseudo-handle"
        if args.entry == "ruff":
            measured = {
                "cpu_seconds": None,
                "peak_working_set_bytes": None,
                "measurement_note": "Ruff native descendant not instrumented;wall time only",
            }
        destination.write_text(json.dumps(measured, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
