"""Calibration-only guard; historical development guards remain immutable."""

from pathlib import Path


class CalibrationScope:
    def __init__(self, root, assignments):
        self.root = Path(root).resolve()
        self.roles = {r["take"]: r["role"] for r in assignments}
        assert len(self.roles) == 201
        self.accessed = set()

    def directory(self, take, operation="read"):
        if self.roles.get(take) != "calibration" or operation != "read":
            raise PermissionError("CALIBRATION_ONLY_FROZEN_INFERENCE")
        path = (self.root / "data/raw/WorkLiDAR-201" / take).resolve()
        if not path.is_relative_to(self.root / "data/raw/WorkLiDAR-201"):
            raise PermissionError("Path escape")
        self.accessed.add(take)
        return path

    def audit(self):
        denied = 0
        for take, role in self.roles.items():
            if role != "calibration":
                try:
                    self.directory(take)
                except PermissionError:
                    denied += 1
                else:
                    raise AssertionError("Role leak")
        assert denied == 168
        return {"accessed": len(self.accessed), "noncalibration_denied": denied, "passed": True}
