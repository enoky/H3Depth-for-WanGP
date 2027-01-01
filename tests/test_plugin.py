"""Run with WanGP on PYTHONPATH and its Python dependencies installed."""
import asyncio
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
        fields = {getattr(c, "label", None): getattr(c, "value", None) for c in ui.blocks.values()}
        self.assertEqual(fields["Frame rate"], "Source")
        self.assertFalse(fields["Automatic strength"])
        self.assertFalse(fields["Automatic convergence"])
        self.assertTrue(fields["Fast BF16 depth head"])
        self.assertEqual(fields["Video VAE"], "Auto")
        self.assertFalse(fields["Audio for depth MKV and preview"])
        self.assertTrue(fields["Audio for comparison, stereo and RGBD"])
        self.assertTrue(any(getattr(c, "value", None) == "Generate depth" for c in ui.blocks.values()))

    def test_refresh_through_gradio(self):
        with gr.Blocks() as ui:
            self.app.state = gr.State({})
            self.app.build()
        handlers = {fn.fn: fn for fn in ui.fns.values() if fn.fn}
        launch = handlers[self.app.generate]
        restore = handlers[self.app.restore_batch]
        poll = handlers[self.app.poll_batch]
        self.assertFalse(restore.queue)
        self.assertFalse(poll.queue)
        self.assertEqual(restore.outputs[4:], launch.inputs[2:-1])
        values = [field.value for field in launch.inputs[2:-1]]
        custom = dict(saved=True, depth_dir="/results/depth", sbs_choices=[plugin.SBS[1]],
                      size=960, input_dir="/videos", output_dir="/results",
                      folder_mode=True, auto_strength=True, profile=1,
                      choices=[plugin.LABELS[0], plugin.LABELS[5]])
        for name, value in custom.items():
            values[plugin.BATCH_FIELDS.index(name)] = value
        run = self.app.background = plugin.BackgroundBatch("owner", threading.Event(), values)

        async def refresh():
            req = gr.Request(username="owner", session_hash="new-browser")
            async def call(handler):
                result = await ui.process_api(handler, [], request=req, session_hash=req.session_hash)
                self.assertFalse(result["is_generating"])
                return result["data"]

            run.update("Clip 1")
            view = await call(restore)
            self.assertEqual(view[0], "Clip 1")
            self.assertTrue(view[1]["active"])
            for name, value in custom.items():
                self.assertEqual(view[4 + plugin.BATCH_FIELDS.index(name)], value)
            run.update("Clip 2")
            self.assertEqual((await call(poll))[0], "Clip 2")
            run.update("Finished", done=True)
            status, timer = await call(poll)
            self.assertEqual(status, "Finished")
            self.assertFalse(timer["active"])
            self.assertTrue(all(v == gr.skip() for v in await call(restore)))

        asyncio.run(asyncio.wait_for(refresh(), timeout=5))

    def test_optional_weights(self):
        self.assertNotIn("Rowan", plugin.check(False, plugin.LABELS[:2]))
        report = plugin.check(True, plugin.LABELS)
        for weight in plugin.cfg.WEIGHTS.values():
            self.assertIn(weight, report)

    def test_worker_lifecycle(self):
        job = dict(source="movie.mov", formats=["compare"], cross=False)
        script = self.root / "worker.py"
        with mock.patch.object(plugin, "__file__", str(self.root / "plugin.py")):
            script.write_text("import time; time.sleep(30)")
            cancel = threading.Event()
            cancel.set()
            self.assertEqual(list(plugin.execute({}, cancel))[-1][0], "Cancelled")
            self.assertFalse(list(plugin.cfg.OUTPUT.iterdir()))
            script.write_text("print('first line' + 'x'*5000); raise ValueError('bad video')")
            job["startup"] = ["--password", "private-value"]
            with self.assertRaisesRegex(gr.Error, "bad video") as error, mock.patch("builtins.print") as console:
                list(plugin.execute(job, threading.Event()))
            log, = (plugin.cfg.OUTPUT / "logs").glob("*.log")
            self.assertIn(str(log), str(error.exception))
            self.assertIn(str(log), str(console.call_args_list))
            text = log.read_text(encoding="utf-8")
            for value in ("first line", "movie.mov", "Traceback", "ValueError: bad video"):
                self.assertIn(value, text)
            self.assertNotIn("private-value", text)
            self.assertFalse(list(plugin.cfg.OUTPUT.glob(".h3depth-*")))
            script.write_text("import sys, pathlib\n"
                              "pathlib.Path(sys.argv[1]).with_name('compare.mp4').write_bytes(b'video')")
            _, preview, files = list(plugin.execute(job, threading.Event()))[-1]
            self.assertEqual([preview], files)
            self.assertTrue(Path(preview).is_file())
            self.assertEqual(len(list(log.parent.glob("*.log"))), 2)
            self.assertEqual(log.read_text(encoding="utf-8"), text)

    def test_folder_mode_without_upload(self):
        state = {}
        for name in ("a.mov", "b.mp4"):
            (self.root / name).touch()
        with mock.patch.object(plugin.cfg, "missing", return_value=[]), \
             mock.patch.object(plugin.cfg, "model_paths", return_value={}), \
             mock.patch.object(plugin, "execute", return_value=[("Complete", None, None)]) as run:
            results = list(self.app.generate(state, None, "0", "end", "24 fps", 512, 124, 12, 5,
                                42, "Auto", 1, False, plugin.LABELS[:2], True, False, False,
                                "Parallel", 5, 0.5, 0, True, str(self.root), str(self.root / "output"), -1, True, False,
                                SimpleNamespace(session_hash="a")))
            self.assertEqual(len(results), 1)
            batch = self.app.background
            with batch.condition:
                self.assertTrue(batch.condition.wait_for(lambda: batch.done, timeout=10))
        self.assertIn("2/2 completed", batch.message)
        self.assertEqual([Path(call.args[0]["source"]).name for call in run.call_args_list], ["a.mov", "b.mp4"])
        self.assertFalse(state["gen"].get("process_status"))
        self.assertFalse(self.app.jobs)

    def test_lock_released_on_failure(self):
        state = {}
        with mock.patch.object(plugin.cfg, "missing", return_value=[]), \
             mock.patch.object(plugin, "execute", side_effect=RuntimeError("failed")):
            with self.assertRaisesRegex(RuntimeError, "failed"):
                list(self.app.generate(state, __file__, "0", "end", "24 fps", 512, 124, 12, 5,
                                       42, "Auto", 1, False, plugin.LABELS[:1], True, False, False,
                                       "Parallel", 5, 0.5, 0, False, "", "", -1, False, False, SimpleNamespace(session_hash="a")))
        self.assertFalse(state["gen"].get("process_status"))
        self.assertFalse(self.app.jobs)

    def test_windows_cancel(self):
        proc = mock.Mock(pid=4321)
        proc.poll.side_effect = [None, 1]
        with mock.patch.object(plugin.os, "name", "nt"), mock.patch.object(plugin.subprocess, "run") as run:
            plugin.stop_worker(proc)
        self.assertEqual(run.call_args.args[0], ["taskkill.exe", "/PID", "4321", "/T", "/F"])
        proc.wait.assert_called_once()
