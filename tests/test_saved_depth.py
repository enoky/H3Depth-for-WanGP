"""CPU integration checks using the installed Rowan exporter and a tiny FFV1 master."""
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from plugins.h3depth import batch, plugin, worker


class SavedDepthTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "clip.mp4"
        self.master = self.root / "clip_depth.mkv"
        self.cancel = threading.Event()
        self.job = dict(source=str(self.src), master=str(self.master), start="0", end="end",
                        rate="Source", formats=["stretch"], paths={}, memory={}, debug=False,
                        strength=5, convergence=.5, cross=False, size3d=0, audio=False, reuse=False)

    def video(self, path, frames=6, rate=24, depth=False):
        options = ["-c:v", "ffv1", "-pix_fmt", "gray16le"] if depth else []
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                        f"testsrc2=s=256x160:r={rate}", "-frames:v", str(frames),
                        *options, str(path)], check=True)

    def test_render_no_h3(self):
        self.video(self.src)
        self.video(self.master, depth=True)
        original = self.master.read_bytes()
        request = self.root / "job.json"
        request.write_text(json.dumps(self.job))
        with patch.object(worker.native, "pipeline", side_effect=AssertionError), \
             patch.object(worker, "validate", side_effect=AssertionError):
            worker.serve(worker.backend(), request)
        self.assertEqual(self.master.read_bytes(), original)
        self.assertTrue(list(self.root.glob("stretch*.mp4")))
        self.assertEqual(json.loads((self.root / "sync.json").read_text())["status"], "verified")

    def test_reject_bad_pairs(self):
        self.video(self.src)
        h3 = worker.backend()
        src = worker.load_video(h3, self.job)
        for opts, error in [({}, "gray16le"), (dict(depth=True, frames=5), "frames"),
                            (dict(depth=True, rate=25), "timestamp mismatch")]:
            self.video(self.master, **opts)
            with self.assertRaisesRegex(ValueError, error):
                worker.saved_master(h3, src, self.job)

    def test_batch_pairs_by_stem_and_resume_checks_master(self):
        self.src.write_bytes(b"original")
        self.master.write_bytes(b"first")
        job = dict(depth_dir=str(self.root), formats=["stretch"])
        with patch.object(plugin, "execute", return_value=[("Complete", None, None)]) as render:
            events = list(plugin.batch_items(job, [self.root / "missing.mp4", self.src],
                                             self.root, self.cancel, Mock()))
        self.assertIn("Missing", events[0][0])
        render.assert_called_once()
        self.assertEqual(render.call_args.args[0]["master"], str(self.master))

        def key(**changes):
            return batch.signature(dict(self.job, **changes), self.src, "test", self.cancel)

        first = key()
        self.assertNotEqual(first, key(strength=7))
        self.master.write_bytes(b"other")
        self.assertNotEqual(first, key())
