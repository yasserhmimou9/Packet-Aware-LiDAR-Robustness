"""Keep incremental independent audits in step with this one benchmark execution."""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_009/revision_001"


def main():
    while not (OUT / "execution_complete.json").exists():
        completed = len(list((OUT / "predictions").glob("*/complete.json")))
        audited = len(list((OUT / "predictions").glob("*/independent_audit.local.json")))
        if completed > audited:
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/audit_phase_009.py"), "--partial"],
                check=True,
                cwd=ROOT,
            )
        else:
            time.sleep(20)
    subprocess.run([sys.executable, str(ROOT / "scripts/audit_phase_009.py")], check=True, cwd=ROOT)
    print("All independent pipeline audits completed", flush=True)


if __name__ == "__main__":
    main()
