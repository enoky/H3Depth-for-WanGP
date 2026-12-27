"""End-to-end frame reader, timestamp and report checks with synthetic depth values."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

import av
import gradio as gr
import numpy as np

from plugins.h3depth import frame_sync, plugin, worker


class SyncTests(unittest.TestCase):
    def setUp(self):
        self.h3 = worker.backend()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "shot.mp4"

    def render(self, rate, variable=False, audio=False, start="0", end="end"):
        args = ["-vf", r"setpts=PTS+gte(N\,10)*8", "-fps_mode", "vfr"] if variable else []
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                        f"testsrc2=s=96x64:r={rate}", "-f", "lavfi", "-i", "sine=r=48000:d=3",
                        "-frames:v", "52", *args, "-c:v", "libx264", "-c:a", "aac", str(self.source)], check=True)
        job = dict(source=str(self.source), rate="Source", start=start, end=end,
                   formats=["ffv1", "compare"], audio=True, depth_audio=audio, debug=False, invert=False)
        src = worker.load_video(self.h3, job)
        io = self.h3.video_io
        master = str(self.root / "working.mkv")
        writer = io.VideoWriter(master, 96, 64, Fraction(src["fps"]), kind="ffv1_gray16")
        with io.FrameReader(src["path"], 96, 64, start=src["start"], duration=src["duration"]) as reader:
            for i, _ in enumerate(reader):
                writer.put(np.full((64, 96), i * 1000, np.uint16))
        writer.close()
        src["decoded_frames"] = reader.count
        depth = dict(source=src, path=master, width=96, height=64, frames=reader.count, fps=src["fps"])
        worker.finish(self.h3, depth, job, self.root)
        report = json.loads((self.root / "sync.json").read_text())
        self.assertEqual(report["errors"], [])
        with av.open(str(self.root / "ffv1.mkv")) as output:
            self.assertEqual(bool(output.streams.audio), audio)
            values = [int(f.to_ndarray()[0, 0]) for f in output.decode(video=0)]
        self.assertEqual(values, [i * 1000 for i in range(report["source"]["frames"])])
        self.assertTrue(report["outputs"]["compare"]["audio"])
        return report

    def test_fractional_rates(self):
        for fps in ("24000/1001", "30000/1001", "24"):
            with self.subTest(fps=fps):
                report = self.render(fps)
                self.assertEqual(report["expected_frames"], 52)
                self.assertLessEqual(report["outputs"]["ffv1"]["max_timestamp_error_ms"], 1)

    def test_trim_and_opt_in_audio(self):
        report = self.render("24", audio=True, start="0.25", end="1.25")
        self.assertEqual(report["expected_frames"], 24)
        self.assertTrue(report["outputs"]["ffv1"]["audio"])

    def test_variable_timing(self):
        report = self.render("25", variable=True)
        self.assertTrue(report["restored_source_timestamps"])
        self.assertEqual(report["outputs"]["ffv1"]["max_timestamp_error_ms"], 0)

    def test_failed_report_survives_without_publishing_bad_output(self):
        info = dict(frames=3)
        depth = dict(source=dict(resample=False), fps="24", frames=2)
        source = (info, [Fraction(i, 24) for i in range(3)], Fraction(3, 24))
        report = frame_sync.validate(depth, {}, source, self.root)
        self.assertEqual(report["status"], "failed")
        script = self.root / "worker.py"
        script.write_text("import pathlib, sys\n"
                          "p = pathlib.Path(sys.argv[1])\n"
                          "p.with_name('ffv1.mkv').write_bytes(b'bad')\n"
                          f"p.with_name('sync.json').write_text({json.dumps(report)!r})")
        job = dict(source=str(self.source), formats=["ffv1"], cross=False, destination=str(self.root / "out"))
        with patch.object(plugin, "__file__", str(self.root / "plugin.py")), self.assertRaisesRegex(gr.Error, "Sync check failed"):
            list(plugin.execute(job, threading.Event()))
        self.assertTrue((self.root / "out/sync/shot_sync.json").is_file())
        self.assertFalse(list(self.root.rglob("*.mkv")))
