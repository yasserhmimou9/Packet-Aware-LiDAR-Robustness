"""Verify all Phase 001 input bytes before any content audit."""

import argparse
from pathlib import Path

from lidar_debias.audit.preservation import verify_originals

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end", action="store_true")
    args = parser.parse_args()
    if (ROOT / "reports/phase_001/ACCEPTANCE.json").exists():
        raise FileExistsError("Preserve completed phase reports")
    output = ROOT / (".tools/phase_001_preservation_end" if args.end else "reports/phase_001")
    result = verify_originals(ROOT, output)
    if args.end:
        (ROOT / "reports/phase_001/PRESERVATION_END.json").write_bytes(
            (output / "PRESERVATION_START.json").read_bytes()
        )
    print(result)
