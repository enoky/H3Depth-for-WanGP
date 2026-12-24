"""Offline release installation and download failure tests."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import install_d10 as d10


def metadata(data):
    return {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class DownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.home, self.models = root / "home", root / "weights"
        self.archive = root / d10.ARCHIVE
        self.files = {"custom_nodes/h3_depth_tools/example.py": b"example", "models/loras/d10": b"test"}
        with zipfile.ZipFile(self.archive, "w") as package:
            for key, value in self.files.items():
                package.writestr(key, value)
            package.writestr("../unexpected", b"invalid")
        release = dict(metadata(self.archive.read_bytes()), files={k: metadata(v) for k, v in self.files.items()})
        replacement = patch.object(d10, "RELEASE", release)
        replacement.start()
        self.addCleanup(replacement.stop)

    def install(self):
        d10.install(self.archive, self.home, self.models)

    @patch("install_d10.subprocess.run")
    def test_allowlist_and_offline_repeat(self, download):
        self.install()
        self.assertEqual((self.models / "loras/d10").read_bytes(), b"test")
        self.assertFalse((self.home.parent / "unexpected").exists())
        self.archive.unlink()
        self.install()
        download.assert_not_called()

    def test_existing_file_preserved(self):
        self.models.mkdir()
        path = self.models / "loras/d10"
        path.parent.mkdir()
        path.write_bytes(b"mine")
        with self.assertRaisesRegex(ValueError, "Existing file differs"):
            self.install()
        self.assertEqual(path.read_bytes(), b"mine")
        self.assertFalse(self.home.exists())

    def test_bad_checksum(self):
        self.archive.write_bytes(b"x" * self.archive.stat().st_size)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.install()
        self.assertFalse(self.home.exists())

    def test_partial_download_never_installed(self):
        self.archive.unlink()
        with patch("install_d10.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.install()
            self.assertIn("--isolated", run.call_args.args[0])
        self.assertFalse(self.models.exists())

    def test_interrupted_extraction(self):
        with patch.object(d10, "digest", side_effect=[d10.RELEASE["sha256"], KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                self.install()
        self.assertEqual(list((self.home / "custom_nodes/h3_depth_tools").iterdir()), [])
        self.install()
        self.assertTrue((self.models / "loras/d10").is_file())
