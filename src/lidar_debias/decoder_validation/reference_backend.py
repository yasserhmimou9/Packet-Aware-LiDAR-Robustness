"""Streaming offline reference bridge;no downloaded CLI/network modules are loaded."""

import base64
import json
import subprocess

import numpy as np

from lidar_debias.reproducibility import sha256_file

SOURCE_SHA256 = "3353a096c1f63963be9842b61c4287fd247b0b98e2f369644a45be2da979ac2f"


class ReferenceBackend:
    def __init__(self, root, source, provenance=True):
        if sha256_file(source) != SOURCE_SHA256:
            raise ValueError("Pinned reference source mismatch")
        self.process = subprocess.Popen(
            [
                "node",
                "--no-addons",
                "--disable-proto=throw",
                str(root / "scripts/reference_decoder_bridge.cjs"),
                str(source),
                "provenance" if provenance else "original",
            ],
            cwd=root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

    def request(self, row):
        self.process.stdin.write(json.dumps(row, allow_nan=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Reference process ended without response")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        for scan in result["completed"]:
            scan["points"] = (
                np.frombuffer(base64.b64decode(scan["points"]), dtype="<f4").reshape(-1, 4).copy()
            )
            if scan["ownership"] is not None:
                scan["ownership"] = (
                    np.frombuffer(base64.b64decode(scan["ownership"]), dtype="<u4")
                    .reshape(-1, 7)
                    .copy()
                )
        return result

    def calibration(self, value):
        return self.request({"kind": "calibration", "value": value})

    def push(self, packet):
        return self.request(
            {
                "kind": "packet",
                "ordinal": packet.ordinal,
                "timestamp": packet.timestamp_ns / 10**6,
                "payload": base64.b64encode(packet.payload).decode("ascii"),
            }
        )

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=10)
        stderr = self.process.stderr.read()
        self.process.stdout.close()
        self.process.stderr.close()
        if self.process.returncode:
            raise RuntimeError("Reference bridge failed: " + stderr)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
