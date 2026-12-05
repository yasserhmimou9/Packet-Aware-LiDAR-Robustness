"""Execute actual software validation without touching completed Phase 000 reports."""

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=ROOT / "reports/phase_001")
    reports = parser.parse_args().reports.resolve()
    if not reports.is_relative_to(ROOT / "reports") or reports.is_relative_to(
        ROOT / "reports/phase_000"
    ):
        raise ValueError("Validation reports must remain separate from Phase 000")
    if (reports / "ACCEPTANCE.json").exists():
        raise FileExistsError("Preserve completed reports; use a new revision")
    env = os.environ.copy()
    env.update(
        {
            "PYTHONHASHSEED": "20261130",
            "UV_CACHE_DIR": str(ROOT / ".uv-cache"),
            "MPLCONFIGDIR": str(ROOT / ".tools/matplotlib"),
        }
    )
    ruff = str(Path(sys.executable).parent / "ruff.exe")
    commands = [
        ("unit_tests", [sys.executable, "-m", "pytest", "-q"]),
        ("ruff_lint", [ruff, "check", "."]),
        ("ruff_format", [ruff, "format", "--check", "."]),
        ("dependency_check", ["uv", "pip", "check", "--python", sys.executable]),
        ("lock_check", ["uv", "lock", "--check", "--offline"]),
    ]
    results = []
    with (reports / "TEST_RESULTS.txt").open("w", encoding="utf-8") as log:
        log.write(f"Executed UTC: {datetime.now(UTC).isoformat()}\n")
        log.write(
            "Synthetic fixtures validate software only; excluded from scientific statistics.\n"
        )
        for name, command in commands:
            result = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
                check=False,
            )
            results.append({"name": name, "command": command, "exit_code": result.returncode})
            log.write(f"\n=== {name} ===\ncommand: {command!r}\n")
            log.write(result.stdout + result.stderr + f"\nexit_code: {result.returncode}\n")
            print(name, result.returncode, flush=True)
    (reports / "VALIDATION.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if any(r["exit_code"] != 0 for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
