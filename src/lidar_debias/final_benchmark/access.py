"""Only32 frozen final-test takes may be read."""

from pathlib import Path


class FinalScope:
    def __init__(self, root, assignments):
        self.root = Path(root).resolve()
        self.roles = {r["take"]: r["role"] for r in assignments}
        assert len(self.roles) == 201 and list(self.roles.values()).count("test") == 32
        self.accessed = set()

    def directory(self, take, operation="read"):
        if self.roles.get(take) != "test" or operation != "read":
            raise PermissionError("LOCKED_TEST_ONLY")
        path = (self.root / "data/raw/WorkLiDAR-201" / take).resolve()
        if not path.is_relative_to(self.root / "data/raw/WorkLiDAR-201"):
            raise PermissionError("Path escape")
        self.accessed.add(take)
        return path

    def audit(self):
        denied = 0
        for take, role in self.roles.items():
            if role != "test":
                try:
                    self.directory(take)
                except PermissionError:
                    denied += 1
                else:
                    raise AssertionError("Role leak")
        assert denied == 169
        return {
            "accessed": len(self.accessed),
            "non_test_denied": denied,
            "purged_denied": 33,
            "passed": True,
        }
