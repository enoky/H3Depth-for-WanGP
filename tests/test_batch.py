import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from plugins.h3depth import batch, plugin


class FolderTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "source"
        self.src.mkdir()
        self.dest = self.src.parent / "results"
        self.work = self.src.parent / "work"
        self.work.mkdir()

    def test_discover(self):
        for name in ("b.MOV", "A.mp4", "notes.txt", "track.mp3"):
            (self.src / name).touch()
        (self.src / "more").mkdir()
        (self.src / "more/other.mp4").touch()
        videos, dest = batch.discover(str(self.src), str(self.dest), ["compare"])
        self.assertEqual([v.name for v in videos], ["A.mp4", "b.MOV"])
        self.assertTrue((dest / "compare").is_dir())
        for path in ("", "relative", str(self.src)):
            with self.assertRaises(ValueError):
                batch.discover(str(self.src), path, ["compare"])

    def test_all_formats(self):
        expected = {"depth/My film.v2_depth.mkv", "compare/My film.v2_compare.mp4",
                    "preview/My film.v2_preview.mp4", "png16/My film.v2_png16.zip"}
        for folder, name in (("stereo", "stereo_LRF"), ("inpaint", "inpaint_LRF"), ("rgbd", "rgbd")):
            for ext in ("mp4", "json"):
                expected.add(f"{folder}/My film.v2_{name}.{ext}")
        for name in ("ffv1.mkv", "compare.mp4", "preview.mp4", "png16.zip"):
            (self.work / name).write_bytes(b"ok")
        for name in ("stretch_3D_LRF", "inpaint_3D_LRF_inpaint", "rgbd_3D_RGBD"):
            (self.work / (name + ".mp4")).write_bytes(b"ok")
            (self.work / (name + ".json")).write_text('{"frames": 3}')
        paths = batch.publish(self.work, self.dest, dict(source="/data/My film.v2.mp4",
                              cross=False, formats=list(plugin.cfg.FORMATS.values())))
        self.assertEqual({str(p.relative_to(self.dest)) for p in paths}, expected)
        for path in paths:
            if path.suffix == ".json":
                self.assertEqual(json.loads(path.read_text()), dict(frames=3, input="My film.v2.mp4",
                                                                   output=path.with_suffix(".mp4").name))

    def test_collision_and_rollback(self):
        job = dict(source="clip.mov", cross=True, formats=["ffv1", "stretch"])
        (self.dest / "stereo").mkdir(parents=True)
        prior = self.dest / "stereo/clip_stereo_RLF.mp4"
        prior.write_bytes(b"original")
        for name in ("ffv1.mkv", "stretch_3D_RLF.mp4", "stretch_3D_RLF.json"):
            (self.work / name).write_bytes(b"broken")
        with self.assertRaises(ValueError):
            batch.publish(self.work, self.dest, job)
        self.assertEqual([p for p in self.dest.rglob("*") if p.is_file()], [prior])
        for name in ("ffv1.mkv", "stretch_3D_RLF.mp4", "stretch_3D_RLF.json"):
            (self.work / name).write_bytes(b"{}")
        paths = batch.publish(self.work, self.dest, job)
        self.assertEqual(paths[0].name, "clip_2_depth.mkv")
        self.assertEqual(paths[1].name, "clip_2_stereo_RLF.mp4")
        self.assertEqual(prior.read_bytes(), b"original")

    def test_batch_worker(self):
        script = self.work / "worker.py"
        script.write_text("""import sys, json, pathlib
p = pathlib.Path(sys.argv[1])
video = pathlib.Path(json.loads(p.read_text())['source'])
if video.stem == 'bad':
    raise ValueError('bad clip')
p.with_name('compare.mp4').write_text(video.name)
""")
        videos = [self.src / name for name in ("clip.mov", "bad.mp4", "clip.mp4")]
        job = dict(formats=["compare"], cross=False)
        with patch.object(plugin, "__file__", str(self.work / "plugin.py")):
            result = list(plugin.execute_batch(job, videos, self.dest, threading.Event()))
            self.assertIn("2/3 completed", result[-1][0])
            self.assertIn("bad.mp4", result[-1][0])
            log, = (self.dest / "logs").glob("*.log")
            text = log.read_text(encoding="utf-8")
            self.assertIn("ValueError: bad clip", text)
            self.assertIn("2/3 completed", text)
            self.assertEqual((self.dest / "compare/clip_compare.mp4").read_text(), "clip.mov")
            self.assertEqual((self.dest / "compare/clip_2_compare.mp4").read_text(), "clip.mp4")
            event = threading.Event()
            run = plugin.execute_batch(job, videos, self.dest, event)
            next(run)
            event.set()
            self.assertIn("Cancelled", list(run)[-1][0])
            self.assertFalse(list(self.dest.glob(".h3depth-*")))
            self.assertEqual(len(list(self.dest.rglob("*.mp4"))), 2)
