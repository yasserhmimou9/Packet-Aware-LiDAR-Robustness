"""Continue this authorized execution once the independent replay audit is complete."""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_009/revision_001"


def main():
    while not (OUT / "independent_pipeline_audit.json").exists():
        time.sleep(20)
    for script in ["analyze_phase_009.py", "verify_metrics_phase_009.py"]:
        subprocess.run([sys.executable, str(ROOT / "scripts" / script)], check=True, cwd=ROOT)
    print("Final metrics and independent numerical verification completed", flush=True)


if __name__ == "__main__":
    main()
