import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1] / "tools/run_pressure_cgroup.py"
spec = importlib.util.spec_from_file_location("run_pressure_cgroup", MODULE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PressureCgroupTest(unittest.TestCase):
    def test_delegated_leaf_moves_only_launcher(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            delegated = root / "system.slice/ds41-pressure-test.service"
            (delegated / "supervisor").mkdir(parents=True)
            (delegated / "server").mkdir()
            for name, value in {"cgroup.controllers": "memory pids", "cgroup.procs": "",
                                "cgroup.subtree_control": ""}.items():
                (delegated / name).write_text(value)
            (delegated / "server/memory.high").write_text("max")
            (delegated / "server/cgroup.procs").write_text("")
            leaf = module.enter_server_leaf(root, "/system.slice/ds41-pressure-test.service/supervisor", 123)
            self.assertEqual(leaf, delegated / "server")
            self.assertEqual((leaf / "cgroup.procs").read_text(), "123\n")
            self.assertEqual((leaf / "memory.high").read_text(), "max")
            self.assertEqual((delegated / "cgroup.subtree_control").read_text(), "+memory\n")
            (delegated / "cgroup.procs").write_text("99\n")
            with self.assertRaisesRegex(ValueError, "contains processes"):
                module.enter_server_leaf(root, "/system.slice/ds41-pressure-test.service/supervisor", 123)

    def test_rejects_foreign_or_unsafe_membership(self):
        for membership in ["", "relative/supervisor", "/user.slice/shared.scope", "/../supervisor"]:
            with self.subTest(membership=membership), self.assertRaises(ValueError):
                module.enter_server_leaf(Path("/unused"), membership, 123)


if __name__ == "__main__":
    unittest.main()
