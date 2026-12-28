"""Drive the Gradio generators with a real, controllable subprocess."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gradio as gr

from plugins.h3depth import plugin


STUB = """
import json, sys, time
from pathlib import Path
work = Path(sys.argv[1]).parent
job = json.loads((work / "request.json").read_text())
src = Path(job["source"])
root = src.parent
with (root / "started").open("a") as out:
    print(src.name, file=out)
print("H3> Decoding")
for _ in range(500):
    if (root / "continue").exists():
        break
    time.sleep(.02)
else:
    raise RuntimeError("timeout waiting for test")
(work / "compare.mp4").write_bytes(src.read_bytes())
report = dict(source={}, expected_frames=4, decoded_frames=4, generated_frames=4,
              status="verified", errors=[], outputs=dict(compare=dict(frames=4)))
(work / "sync.json").write_text(json.dumps(report))
"""


class BackgroundTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name)
        self.dest = self.src / "out"
        for name in ("first.mp4", "second.mp4"):
            (self.src / name).write_bytes(b"clip")
        (self.src / "worker.py").write_text(STUB)
        self.enterContext(patch.object(plugin, "__file__", str(self.src / "plugin.py")))
        self.enterContext(patch.object(plugin.cfg, "PYTHON", Path(sys.executable)))
        self.enterContext(patch.object(plugin.cfg, "missing", return_value=[]))
        self.enterContext(patch.object(plugin.cfg, "model_paths", return_value={}))
        self.app = plugin.H3DepthPlugin()
        self.app.setup_ui()
        self.state = {}
        self.viewer = SimpleNamespace(session_hash="reopened", username="owner")

    def launch(self, size=512, resume=True):
        return self.app.generate(self.state, None, "0", "end", "Source", size, 124, 12, 5,
                                 42, "Auto", 1, False, [plugin.LABELS[1]], True, False, False,
                                 "Parallel", 5, .5, 0, True, str(self.src), str(self.dest),
                                 -1, False, False, SimpleNamespace(session_hash="original", username="owner"),
                                 resume=resume)

    def wait_finished(self):
        run = self.app.background
        with run.condition:
            self.assertTrue(run.condition.wait_for(lambda: run.done, timeout=10))
        message, timer = self.app.poll_batch(self.viewer)
        self.assertFalse(timer["active"])
        return message

    def finish(self, **kwargs):
        self.assertEqual(len(list(self.launch(**kwargs))), 1)
        return self.wait_finished()

    def detach(self):
        # Submission ends immediately even though the subprocess is blocked.
        first, = list(self.launch())
        self.assertTrue(first[3]["active"])
        run = self.app.background
        with run.condition:
            self.assertTrue(run.condition.wait_for(lambda: "Decoding" in run.message, timeout=10))
        self.assertTrue(self.state["gen"]["process_status"])
        self.assertFalse(run.cancel.is_set())

    def test_disconnect_reconnect_and_resume(self):
        self.detach()
        with self.assertRaisesRegex(gr.Error, "busy"):
            next(self.launch())
        other = SimpleNamespace(session_hash="other", username="other")
        with self.assertRaises(gr.Error):
            self.app.reconnect(other)
        self.assertTrue(all(v == gr.skip() for v in self.app.restore_batch(other)))
        self.app.cancel(other)
        self.assertFalse(self.app.background.cancel.is_set())
        view = self.app.restore_batch(self.viewer)
        self.assertEqual(view, self.app.reconnect(self.viewer))
        self.assertIn("Decoding", view[0])
        self.assertTrue(view[1]["active"])
        self.assertFalse(view[2]["visible"])
        self.assertTrue(view[3]["visible"])
        fields = dict(zip(plugin.BATCH_FIELDS, view[4:], strict=True))
        self.assertTrue(fields["folder_mode"])
        self.assertEqual(fields["input_dir"], str(self.src))
        self.assertEqual(fields["output_dir"], str(self.dest))
        self.assertEqual(fields["choices"], [plugin.LABELS[1]])
        self.assertEqual(fields["size"], 512)
        self.assertFalse(fields["reuse"])
        self.assertEqual(len(self.app.poll_batch(self.viewer)), 2)
        (self.src / "continue").touch()
        run = self.app.background
        with run.condition:
            self.assertTrue(run.condition.wait_for(lambda: run.done, timeout=10))
        self.assertFalse(self.state["gen"].get("process_status"))
        self.assertIn("2/2 completed", self.app.reconnect(self.viewer)[0])
        self.assertEqual((self.src / "started").read_text().splitlines(), ["first.mp4", "second.mp4"])
        self.assertIn("2 reused", self.finish())
        self.assertEqual(len((self.src / "started").read_text().splitlines()), 2)
        (self.dest / "compare/second_compare.mp4").write_bytes(b"oops")
        self.assertIn("1 reused", self.finish())
        self.assertEqual((self.dest / "compare/second_2_compare.mp4").read_bytes(), b"clip")
        (self.src / "first.mp4").write_bytes(b"edit")
        self.assertIn("1 reused", self.finish())
        self.assertIn("0 reused", self.finish(size=640))
        self.assertIn("0 reused", self.finish(resume=False))

    def test_cancel_from_new_session(self):
        self.detach()
        self.app.cancel(self.viewer)
        result = self.wait_finished()
        self.assertIn("Cancelled · 0/2", result)
        self.assertFalse(self.state["gen"].get("process_status"))
        self.assertFalse(list(self.dest.glob(".h3depth-*")))
        self.assertFalse(list(self.dest.rglob("*.mp4")))
        log, = (self.dest / "logs").glob("*.log")
        self.assertIn("Cancelled", log.read_text(encoding="utf-8"))

    def test_fatal_failure_releases_gpu(self):
        with patch.object(plugin, "execute_batch", side_effect=RuntimeError("fatal error")):
            self.assertIn("fatal error", self.finish())
        self.assertFalse(self.state["gen"].get("process_status"))
