"""Exercise real subprocess control and worker loop with tiny stand-ins for GPU inference."""
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from plugins.h3depth import native, plugin

# Run through the same isolated Python entry point as WanGP. A different
# process generates a new token each time it loads a pipeline.
STUB = """
import contextlib, json, os, sys, time, uuid
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, ROOT)
sys.modules["torch"] = SimpleNamespace(inference_mode=contextlib.nullcontext,
    cuda=SimpleNamespace(empty_cache=lambda: None))
from plugins.h3depth import worker

def record(event):
    with Path(__file__).with_name("events").open("a") as f:
        print(event, file=f)

@contextlib.contextmanager
def pipeline(h3, paths, caption, memory):
    record("load")
    try:
        yield dict(token=uuid.uuid4().hex, up2x=paths.get("2x"),
                   park=lambda: record("park"), release=lambda: record("release"))
    finally:
        record("close")

def depth(pipe, video, *args, **kwargs):
    assert "_tokens" not in pipe
    pipe["_tokens"] = "used"
    if video == "crash":
        os._exit(9)
    if video == "slow":
        worker.status("Sleeping")
        time.sleep(30)
    if pipe["up2x"]:
        pipe["release"]()
    Path(args[-1]).write_text(pipe["token"])
    return dict(path=args[-1], width=8, height=8, frames=1)

def export(h3, depth, job, dest):
    (dest / "compare.mp4").write_text(Path(depth["path"]).read_text())

worker.finish = export
worker.validate = lambda job: None
worker.load_video = lambda h3, job: Path(job["source"]).stem
worker.native.pipeline = pipeline
h3 = SimpleNamespace(long_video=SimpleNamespace(run_depth=depth), export3d=SimpleNamespace())
worker.serve(h3, Path(sys.argv[1]), sys.stdin if "--batch" in sys.argv else None)
"""


class ReuseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "résults with spaces"
        root = str(Path(plugin.__file__).parents[2])
        (self.root / "worker.py").write_text(STUB.replace("ROOT", repr(root)))
        stub = patch.object(plugin, "__file__", str(self.root / "plugin.py"))
        stub.start()
        self.addCleanup(stub.stop)
        self.job = dict(formats=["compare"], cross=False, paths={}, memory={"profile": 3.5},
                        size=512, window=124, context=12, seed=42, blend=5, packing=0,
                        sensitivity=1, reuse=True)

    def batch(self, *names):
        videos = [Path(name + ".mov") for name in names]
        return list(plugin.execute_batch(self.job, videos, self.dest, threading.Event()))[-1][0]

    def token(self, name):
        return (self.dest / "compare" / (name + "_compare.mp4")).read_text()

    def events(self):
        return (self.root / "events").read_text().splitlines()

    def test_crash_restarts_for_remaining_videos(self):
        result = self.batch("first", "second", "crash", "third")
        self.assertIn("3/4 completed", result)
        self.assertIn("crash.mov", result)
        log, = (self.dest / "logs").glob("*.log")
        self.assertIn(str(log), result)
        text = log.read_text(encoding="utf-8")
        self.assertIn("exited with code 9", text)
        self.assertLess(text.index("first.mov"), text.index("crash.mov"))
        self.assertLess(text.index("crash.mov"), text.index("third.mov"))
        self.assertEqual(self.token("first"), self.token("second"))
        self.assertNotEqual(self.token("second"), self.token("third"))
        self.assertEqual(self.events(), ["load", "park", "park", "load", "park", "close"])
        self.assertFalse(list(self.dest.glob(".h3depth-*")))

    def test_upscale_parks_instead_of_releasing(self):
        self.job["paths"]["2x"] = "up"
        self.assertIn("2/2 completed", self.batch("one", "two"))
        self.assertEqual(self.events(), ["load", "park", "park", "close"])

    def test_opt_out(self):
        self.job["reuse"] = False
        self.assertIn("2/2 completed", self.batch("one", "two"))
        self.assertNotEqual(self.token("one"), self.token("two"))
        self.assertEqual(self.events(), ["load", "close", "load", "close"])

    def test_cancel_during_inference(self):
        cancel = threading.Event()
        videos = [Path("one.mov"), Path("slow.mov"), Path("never.mov")]
        for message, _, _ in plugin.execute_batch(self.job, videos, self.dest, cancel):
            if "Sleeping" in message:
                cancel.set()
        self.assertIn("Cancelled · 1/3", message)
        self.assertTrue(self.token("one"))
        self.assertFalse(list(self.dest.glob(".h3depth-*")))

    def test_startup_filters_host_flags(self):
        with patch("sys.argv", ["wgp.py", "--max-ram", "52", "--max-vram=21", "--password", "secret"]), \
             patch("shared.cuda_memory.VRAM_ALLOCATOR", "vmm_spill"):
            self.assertEqual(plugin.startup_options(), ["--vram-allocator", "vmm_spill",
                                                         "--max-ram", "52", "--max-vram", "21"])

    def test_memory_profile(self):
        host = SimpleNamespace(get_default_profile=lambda kind: 0, preload_budget=lambda kind: 256,
                               dynamic_preload=lambda profile, kind: profile == 0)
        inherited = plugin.memory_settings(host, -1)
        self.assertEqual(inherited, dict(profile=0, preload=256, dynamic=True))
        for choice in plugin.PROFILES.values():
            settings = plugin.memory_settings(host, choice)
            options = native.profile_options(json.loads(json.dumps(settings)))
            self.assertEqual(options["profile_no"], int(max(0, choice)))
            self.assertEqual(options["minimumBudget"], 256)
            if choice == 3.5:
                self.assertIs(options["pinnedMemory"], False)
            if choice == 4.5:
                self.assertIs(options["asyncTransfers"], False)
        self.assertEqual(plugin.memory_settings(SimpleNamespace(server_config={"video_profile": 2}), -1)["profile"], 2)
        self.assertEqual(plugin.memory_settings(SimpleNamespace(), -1)["profile"], 5)
