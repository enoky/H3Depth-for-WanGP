"""Run with WanGP on PYTHONPATH and its Python dependencies installed."""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock
import tempfile
import threading
import sys

import gradio as gr
from plugins.h3depth import plugin


class PluginTests(TestCase):
    def setUp(self):
        self.app = plugin.H3DepthPlugin()
        self.app.setup_ui()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        cfg = mock.patch.multiple(plugin.cfg, OUTPUT=self.root / "out", PYTHON=Path(sys.executable),
                                  MODELS=self.root, CAPTION=self.root / "caption")
        cfg.start()
        self.addCleanup(cfg.stop)

    def test_tab(self):
        with gr.Blocks() as ui:
            self.app.state = gr.State({})
            self.app.build()
        self.assertIn("H3Depth", self.app.tabs)
        layout, = [c for c in ui.blocks.values() if getattr(c, "label", None) == "Stereo layout"]
        self.assertEqual(layout.value, "Parallel")
        self.assertTrue(any(getattr(c, "value", None) == "Generate depth" for c in ui.blocks.values()))

    def test_optional_weights(self):
        self.assertNotIn("Rowan", plugin.check(False, plugin.LABELS[:2]))
        report = plugin.check(True, plugin.LABELS)
        for weight in plugin.cfg.WEIGHTS.values():
            self.assertIn(weight, report)

    def test_worker_lifecycle(self):
        script = self.root / "worker.py"
        with mock.patch.object(plugin, "__file__", str(self.root / "plugin.py")):
            script.write_text("import time; time.sleep(30)")
            cancel = threading.Event()
            cancel.set()
            self.assertEqual(list(plugin.execute({}, cancel))[-1][0], "Cancelled")
            self.assertFalse(list(plugin.cfg.OUTPUT.iterdir()))
            script.write_text("raise ValueError('bad video')")
            with self.assertRaisesRegex(gr.Error, "bad video"):
                list(plugin.execute({}, threading.Event()))
            self.assertFalse(list(plugin.cfg.OUTPUT.iterdir()))
            script.write_text("import sys, pathlib\n"
                              "pathlib.Path(sys.argv[1]).with_name('compare.mp4').write_bytes(b'video')")
            _, preview, files = list(plugin.execute({}, threading.Event()))[-1]
            self.assertEqual([preview], files)
            self.assertTrue(Path(preview).is_file())

    def test_lock_released_on_failure(self):
        state = {}
        with mock.patch.object(plugin.cfg, "missing", return_value=[]), \
             mock.patch.object(plugin, "execute", side_effect=RuntimeError("failed")):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                list(self.app.generate(state, __file__, "0", "end", "24 fps", 512, 124, 12, 5,
                                       42, "Auto", 1, False, plugin.LABELS[:1], True, False, False,
                                       "Parallel", 5, 0.5, 0, SimpleNamespace(session_hash="a")))
        self.assertFalse(state["gen"].get("process_status"))
        self.assertFalse(self.app.jobs)
