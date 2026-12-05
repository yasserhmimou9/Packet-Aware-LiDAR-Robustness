"""Retrieve public bibliographic metadata only; never fetch training data or run repository code."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from lidar_debias.literature.sources import verify_seed

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", type=Path, default=ROOT / "configs/phase_002_reference_seeds.json"
    )
    args = parser.parse_args()
    if (ROOT / "reports/phase_002/ACCEPTANCE.json").exists():
        raise FileExistsError("Preserve completed review; use a new revision")
    seeds = json.loads(args.seeds.read_text(encoding="utf-8"))
    output = ROOT / "outputs/phase_002"
    results = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(verify_seed, seed, output / "sources"): seed for seed in seeds}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            (output / f"sources/{result['id']}_verification.json").write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            print(
                result["id"],
                result["bibliography_verified"],
                result["metadata"].get("title", ""),
                flush=True,
            )
    results.sort(key=lambda row: row["id"])
    (output / "verified_metadata.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
