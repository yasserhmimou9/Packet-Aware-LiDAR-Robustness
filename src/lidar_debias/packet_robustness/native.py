"""Binary callback streaming from the reviewed local reference process."""

import json
import subprocess

import numpy as np


def read_exact(stream, count):
    data = bytearray()
    while len(data) < count:
        block = stream.read(count - len(data))
        if not block:
            raise ValueError("Truncated replay response")
        data.extend(block)
    return data


class NativeReplay:
    def __init__(self, root, take, mask):
        self.process = subprocess.Popen(
            [
                "node",
                "--no-addons",
                "--disable-proto=throw",
                str(root / "scripts/native_loss_replay.cjs"),
                str(
                    root
                    / "outputs/phase_002b/sources/acquisition"
                    / "WorkLiDAR-201 Collection/src/decoder.js"
                ),
                str(take / "raw.pcap"),
                str(take / "calibration.json"),
                str(mask),
            ],
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.summary = None

    def __iter__(self):
        while line := self.process.stdout.readline():
            row = json.loads(line)
            if row["kind"] == "end":
                self.summary = row
                break
            count = row["points"]
            points = np.frombuffer(
                read_exact(self.process.stdout, count * 16), dtype="<f4"
            ).reshape(-1, 4)
            ownership = np.frombuffer(
                read_exact(self.process.stdout, count * 28), dtype="<u4"
            ).reshape(-1, 7)
            yield row, points, ownership
        self.process.wait(timeout=15)
        error = self.process.stderr.read().decode("utf-8", errors="replace")
        if self.process.returncode or self.summary is None:
            raise RuntimeError("Native replay failed: " + error)
