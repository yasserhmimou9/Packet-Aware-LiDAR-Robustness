"""Install only the externally obtained pinned decoder into a separate private workspace."""

import argparse
import hashlib
from pathlib import Path

EXPECTED = "3353a096c1f63963be9842b61c4287fd247b0b98e2f369644a45be2da979ac2f"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--decoder",
        type=Path,
        required=True,
        help="Locally obtained decoder.js from the pinned upstream archive",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        required=True,
        help="Private reproduction/validation workspace, not the distributable candidate",
    )
    args = parser.parse_args()
    data = args.decoder.read_bytes()
    if hashlib.sha256(data).hexdigest() != EXPECTED:
        raise ValueError("Pinned decoder SHA-256 mismatch")
    target = (
        args.workspace
        / "outputs/phase_002b/sources/acquisition/WorkLiDAR-201 Collection/src/decoder.js"
    )
    if target.exists() and target.read_bytes() != data:
        raise FileExistsError("Refusing to replace an existing different decoder")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    print("Pinned external decoder installed locally; no participant data or runtime npm packages.")


if __name__ == "__main__":
    main()
