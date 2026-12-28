"""Offline release installation and download failure tests."""
import hashlib
from io import BytesIO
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

    @patch("install_d10.urlopen")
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

    @patch("install_d10.urlopen")
    def test_resumed_download(self, download):
        data = self.archive.read_bytes()
        self.archive.unlink()
        part = self.archive.with_suffix(".zip.part")
        part.write_bytes(data[:12])
        response = BytesIO(data[12:])
        response.status = 206
        response.headers = {"Content-Range": f"bytes 12-{len(data)-1}/{len(data)}"}
        download.return_value = response
        self.install()
        request = download.call_args.args[0]
        self.assertTrue(request.full_url.startswith("https://huggingface.co/Rowan3D/H3Depth/resolve/"))
        self.assertEqual(request.get_header("Range"), "bytes=12-")
        self.assertEqual(self.archive.read_bytes(), data)
        self.assertFalse(part.exists())

    @patch("install_d10.time.sleep")
    @patch("install_d10.urlopen")
    def test_partial_download_never_installed(self, download, sleep):
        self.archive.unlink()
        response = BytesIO(b"partial")
        response.status = 200
        download.side_effect = [response, TimeoutError(), TimeoutError()]
        with self.assertRaisesRegex(RuntimeError, "Download failed"):
            self.install()
        self.assertFalse(self.archive.exists())
        self.assertFalse(self.models.exists())

    @patch("install_d10.urlopen")
    def test_ignored_range_restarts_and_checks_hash(self, download):
        response = BytesIO(b"x" * self.archive.stat().st_size)
        response.status = 200
        download.return_value = response
        self.archive.unlink()
        self.archive.with_suffix(".zip.part").write_bytes(b"partial")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.install()
        self.assertFalse(self.archive.exists())
        self.assertFalse(self.home.exists())

    def test_legacy_reuse_and_partial_upgrade(self):
        marker = "custom_nodes/h3_depth_tools/__init__.py"
        name = "custom_nodes/h3_depth_tools/example.py"
        for path in (marker, name):
            dest = self.home / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"old")
        legacy = dict(size=1, files={p: metadata(b"old") for p in (marker, name)})
        with patch.object(d10, "LEGACY", legacy):
            self.install()
            self.assertEqual((self.home / name).read_bytes(), b"old")
            (self.home / marker).unlink()
            self.install()
            self.assertEqual((self.home / name).read_bytes(), b"example")

    def test_interrupted_extraction(self):
        with patch.object(d10, "digest", side_effect=[d10.RELEASE["sha256"], KeyboardInterrupt]):
            with self.assertRaises(KeyboardInterrupt):
                self.install()
        self.assertEqual(list((self.home / "custom_nodes/h3_depth_tools").iterdir()), [])
        self.install()
        self.assertTrue((self.models / "loras/d10").is_file())
