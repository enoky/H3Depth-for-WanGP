"""Run with the isolated H3 interpreter. No GPU or model weights needed."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import zipfile

from plugins.h3depth import worker


class ExportTest(unittest.TestCase):
    def test_exports(self):
        h3 = worker.backend(cpu=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = str(root / "input.mp4")
            master = str(root / "depth.mkv")
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc2=s=512x256:r=24", "-f", "lavfi", "-i", "sine",
                            "-t", "1", "-c:v", "libx264", source], check=True)
            subprocess.run(["ffmpeg", "-v", "error", "-i", source, "-frames:v", "6",
                            "-c:v", "ffv1", "-pix_fmt", "gray16le", master], check=True)
            video, = h3.H3LoadVideo().load("", "0:00.25", "0.5", "24 fps", source)["result"]
            self.assertEqual(video["frames_est"], 6)
            with self.assertRaises(ValueError):
                h3.H3LoadVideo().load("", "0.5", "0.25", "Source", source)
            depth = dict(path=master, source=video, frames=6, fps="24", width=512, height=256)
            job = dict(formats=["ffv1", "compare", "preview", "png16", "stretch", "rgbd"],
                       cross=True, audio=True, invert=False, debug=False,
                       strength=5, convergence=0.5, size3d=0)
            worker.export(h3, depth, job, root)
            with zipfile.ZipFile(root / "png16.zip") as frames:
                self.assertEqual(len(frames.namelist()), 6)
                self.assertEqual(frames.read("000000.png")[24], 16)
            self.assertTrue((root / "rgbd_3D_RGBD.json").exists())
            outputs = [root / "ffv1.mkv", *[p for p in root.glob("*.mp4") if str(p) != source]]
            self.assertEqual(len(outputs), 5)
            for path in outputs:
                streams = json.loads(subprocess.check_output([
                    "ffprobe", "-v", "error", "-count_frames", "-show_streams",
                    "-of", "json", str(path)]))["streams"]
                self.assertEqual(streams[0]["nb_read_frames"], "6", path)
                self.assertEqual(streams[1]["codec_type"], "audio", path)
                if path.suffix == ".mkv":
                    self.assertEqual(streams[0]["pix_fmt"], "gray16le")
                    self.assertEqual(streams[0]["codec_name"], "ffv1")
