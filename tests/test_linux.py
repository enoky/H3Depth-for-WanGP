"""Offline Linux setup checks using a temporary WanGP layout."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import install_local as setup


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux launcher")
class LinuxTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "WanGP with spaces"

    def test_existing_manual_interpreter_keeps_virtualenv(self):
        python = self.root / "env/bin/python"
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        with patch("builtins.input", return_value=str(python)):
            self.assertEqual(setup.find_python(self.root), python)

    def test_fresh_launcher(self):
        root = self.root
        python = root / "env_uv/bin/python"

        def simulate(cmd, **kwargs):
            if "setup.py" in cmd:
                python.parent.mkdir(parents=True)
                (root / "wgp.py").touch()
                (root / "models/minimax_h3").mkdir(parents=True)
                (root / "models/minimax_h3/minimax_h3_main.py").touch()
                (python.parent / "activate").write_text("export ACTIVATED=1\n")
                python.write_text("""#!/bin/bash
[[ $ACTIVATED == 1 && $1 == wgp.py && $2 == "one argument" ]] || exit 9
if [[ ! -f restarted ]]; then touch restarted; exit 42; fi
exit 7
""")
                python.chmod(0o755)

        with (patch.object(setup, "require_tools"), patch.object(setup.install_d10, "install") as d10,
              patch.object(setup.prepare_rowan, "prepare"), patch.dict(os.environ, {}, clear=True),
              patch("subprocess.run", side_effect=simulate) as run):
            setup.install(root, True)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(commands[0][:2], ["git", "clone"])
        self.assertEqual(commands[1][-5:], ["setup.py", "install", "--env", "uv", "--auto"])
        self.assertEqual(commands[2][0], python)
        self.assertEqual(d10.call_args.args[1], root / "H3Depth")
        self.assertIn("h3depth", json.loads((root / "wgp_config.json").read_text())["enabled_plugins"])
        launcher = root / "Start_H3Depth.sh"
        result = subprocess.run([launcher, "one argument"], timeout=5)
        self.assertEqual(result.returncode, 7)
        self.assertTrue((root / "restarted").exists())

    def test_existing_folder_is_protected(self):
        self.root.mkdir()
        (self.root / "keep").touch()
        with patch("subprocess.run") as run, self.assertRaises(ValueError):
            setup.fresh_install(self.root)
        run.assert_not_called()
