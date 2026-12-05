"""Development-only access guard independent of the immutable Phase005 guard."""

from pathlib import Path


class DevelopmentScope:
    def __init__(self, root, assignments):
        self.root = Path(root).resolve()
        self.roles = {row["take"]: row["role"] for row in assignments}
        if len(self.roles) != 201:
            raise ValueError("Expected 201 unique metadata assignments")
        self.accessed = set()

    def directory(self, take, operation="read"):
        role = self.roles.get(take)
        if role not in {"train", "validation"}:
            raise PermissionError("SEALED_ROLE")
        if operation == "update" and role != "train":
            raise PermissionError("VALIDATION_CANNOT_UPDATE")
        if operation not in {"read", "update"}:
            raise ValueError("Unknown operation")
        path = (self.root / "data/raw/WorkLiDAR-201" / take).resolve()
        if not path.is_relative_to(self.root / "data/raw/WorkLiDAR-201"):
            raise PermissionError("Path escape")
        self.accessed.add(take)
        return path

    def audit(self):
        assert all(self.roles[t] in {"train", "validation"} for t in self.accessed)
        denied = 0
        for take, role in self.roles.items():
            if role not in {"train", "validation"}:
                try:
                    self.directory(take)
                except PermissionError:
                    denied += 1
                else:
                    raise AssertionError("Role leak")
        assert denied == 98
        return dict(accessed=len(self.accessed), sealed_paths_denied=denied, passed=True)
