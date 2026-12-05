"""Execute Phase 000 checks and record real commands, exit codes and durations."""

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from lidar_debias.environment import collect_environment

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/phase_000"

SMOKE = """
import io, importlib.metadata, json
import numpy as np, pandas as pd, scipy.linalg, sklearn.metrics
import torch, yaml, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import open3d as o3d
import lidar_debias
from lidar_debias.reproducibility import load_config
assert importlib.metadata.version('lidar-debias') == lidar_debias.__version__
assert pd.DataFrame({'x':[1,2]}).shape == (2,1)
assert np.allclose(scipy.linalg.solve(np.eye(2),np.ones(2)),np.ones(2))
assert sklearn.metrics.accuracy_score([0,1],[0,1]) == 1
arr=np.array([1,2],dtype=np.float32)
np.testing.assert_array_equal(torch.from_numpy(arr).numpy(),arr)
pc=o3d.geometry.PointCloud(); pc.points=o3d.utility.Vector3dVector(np.zeros((2,3)))
assert len(pc.points)==2
fig,ax=plt.subplots();ax.plot([0,1],[0,1]);buffer=io.BytesIO()
fig.savefig(buffer,format='png');plt.close(fig);assert len(buffer.getvalue())>0
assert yaml.safe_load('value: 1')['value']==1
assert load_config('configs/phase_000.yaml')['phase']=='000'
print(json.dumps({'package_import':'ok','version':lidar_debias.__version__,
                 'numpy_torch_bridge':'ok','open3d':'ok','matplotlib_agg':'ok',
                 'cuda_available':torch.cuda.is_available()}))
"""


def main():
    python = sys.executable
    ruff = str(Path(python).parent / ("ruff.exe" if os.name == "nt" else "ruff"))
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "20261129"
    env["UV_CACHE_DIR"] = str(ROOT / ".uv-cache")
    env["MPLCONFIGDIR"] = str(ROOT / ".tools/matplotlib")
    commands = [
        ("unit_tests", [python, "-m", "pytest", "-q"]),
        ("static_lint", [ruff, "check", "."]),
        ("static_format", [ruff, "format", "--check", "."]),
        ("dependency_consistency", ["uv", "pip", "check", "--python", python]),
        ("installation_and_stack_smoke", [python, "-c", SMOKE]),
    ]
    results = []
    with (REPORTS / "TEST_RESULTS.txt").open("w", encoding="utf-8") as log:
        log.write(f"Executed UTC: {datetime.now(UTC).isoformat()}\n")
        log.write("Synthetic infrastructure checks only; no model training or data audit.\n")
        for name, args in commands:
            started = time.monotonic()
            result = subprocess.run(
                args,
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=300,
            )
            record = {
                "name": name,
                "command": args,
                "exit_code": result.returncode,
                "duration_seconds": round(time.monotonic() - started, 3),
            }
            results.append(record)
            log.write(f"\n=== {name} ===\ncommand: {args!r}\n")
            log.write(result.stdout + result.stderr)
            log.write(f"\nexit_code: {result.returncode}\n")
            log.flush()
            print(name, result.returncode, flush=True)
    (REPORTS / "VALIDATION.json").write_text(
        json.dumps({"checks": results}, indent=2) + "\n", encoding="utf-8"
    )
    (REPORTS / "ENVIRONMENT.json").write_text(
        json.dumps(collect_environment(ROOT), indent=2) + "\n", encoding="utf-8"
    )
    if any(item["exit_code"] != 0 for item in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
