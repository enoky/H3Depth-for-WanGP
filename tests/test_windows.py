"""Offline orchestration checks. The Windows programs and GPU are simulated."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import install_local as setup


class WindowsTests(unittest.TestCase):
    def setUp(self):
        windows = patch.object(setup, "WINDOWS", True)
        windows.start()
        self.addCleanup(windows.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "WanGP with spaces"
        self.config = self.root / "wgp_config.json"
        self.python = self.root / "env_uv/Scripts/python.exe"

    def host(self):
        self.python.parent.mkdir(parents=True)
        self.python.touch()
        (self.root / "wgp.py").touch()
        (self.root / "models/minimax_h3").mkdir(parents=True)
        (self.root / "models/minimax_h3/minimax_h3_main.py").touch()
        self.config.write_text(json.dumps(dict(enabled_plugins=["other"], checkpoints_paths=["models here"],
                                               keep=True)))

    def test_refuse_nonempty_root(self):
        self.host()
        with patch("subprocess.run") as run, self.assertRaises(ValueError):
            setup.fresh_install(self.root)
        run.assert_not_called()

    def test_fresh(self):
        def simulate(cmd, **kwargs):
            if "setup.py" in cmd:
                self.host()
        with (patch.object(setup, "require_tools"), patch.object(setup.install_d10, "install"),
              patch.object(setup.prepare_rowan, "prepare"), patch("subprocess.run", side_effect=simulate) as run):
            setup.install(self.root, True)
        commands = [c.args[0] for c in run.call_args_list]
        self.assertEqual(commands[0][:2], ["git", "clone"])
        self.assertEqual(commands[1][-5:], ["setup.py", "install", "--env", "uv", "--auto"])
        self.assertTrue((self.root / "Start_H3Depth.bat").is_file())
        self.assertTrue((self.root / "plugins/h3depth/batch.py").is_file())
        for names in setup.BASE.values():
            self.assertTrue(any(names[0] in cmd and self.root / "models here" in cmd for cmd in commands))

    def test_existing_repeat(self):
        self.host()
        old = self.config.read_bytes()
        for names in setup.BASE.values():
            path = self.root / "models here" / names[-1]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        with (patch.object(setup, "require_tools"), patch.object(setup.install_d10, "install"),
              patch.object(setup.prepare_rowan, "prepare"), patch.object(setup, "find_python", return_value=self.python),
              patch("subprocess.run") as run):
            setup.install(self.root, False)
            setup.install(self.root, False)
        for call in run.call_args_list:
            cmd = call.args[0]
            self.assertEqual(cmd[0], self.python)
            self.assertNotIn("setup.py", cmd)
            self.assertNotIn("hf_hub_download", str(cmd))
        self.assertEqual((self.root / "wgp_config.before-h3depth.json").read_bytes(), old)
        self.assertEqual(json.loads(self.config.read_text()), dict(enabled_plugins=["other", "h3depth"],
                         checkpoints_paths=["models here"], keep=True))

    def test_interpreter(self):
        self.host()
        (self.root / "installation").mkdir()
        (self.root / "installation/environments.py").touch()
        with patch("subprocess.run", return_value=Mock(returncode=0, stdout=str(self.python))):
            self.assertEqual(setup.find_python(self.root), self.python)
