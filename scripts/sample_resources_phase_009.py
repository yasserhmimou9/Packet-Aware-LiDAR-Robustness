"""Point-in-time physical GPU telemetry; not a continuous peak measurement."""

import csv
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase_009/revision_001"
run = subprocess.run(
    [
        "nvidia-smi",
        "--query-gpu=temperature.gpu,utilization.gpu,memory.used,power.draw",
        "--format=csv,noheader,nounits",
    ],
    capture_output=True,
    text=True,
    check=True,
)
values = next(csv.reader(run.stdout.splitlines()))
row = {
    "utc": datetime.now(UTC).isoformat(),
    "temperature_C": float(values[0]),
    "utilization_percent": float(values[1]),
    "physical_memory_used_MiB": float(values[2]),
    "power_W": float(values[3]),
    "free_disk_bytes": shutil.disk_usage(ROOT).free,
}
target = OUT / "physical_gpu_samples.csv"
exists = target.exists()
with target.open("a", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(row))
    if not exists:
        writer.writeheader()
    writer.writerow(row)
print(json.dumps(row))
