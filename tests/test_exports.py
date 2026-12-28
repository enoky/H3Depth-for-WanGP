"""Run with the WanGP interpreter. No GPU or model weights needed."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import numpy as np

from plugins.h3depth import batch, worker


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
            worker.finish(h3, depth, job, root)
            with zipfile.ZipFile(root / "png16.zip") as frames:
                self.assertEqual(len(frames.namelist()), 6)
                self.assertEqual(frames.read("000000.png")[24], 16)
            rgbd = json.loads((root / "rgbd_3D_RGBD.json").read_text())
            self.assertEqual(rgbd["format"], "rgbd-v2")
            self.assertEqual(rgbd["frames"], 6)
            self.assertEqual(rgbd["rgbd"]["rects"]["depth"], [0, 256, 512, 256])
            self.assertEqual(rgbd["rgbd"]["rects"]["strip"], [0, 640, 512, 16])
            outputs = [root / "ffv1.mkv", *[p for p in root.glob("*.mp4") if str(p) != source]]
            self.assertEqual(len(outputs), 5)
            for path in outputs:
                streams = json.loads(subprocess.check_output([
                    "ffprobe", "-v", "error", "-count_frames", "-show_streams",
                    "-of", "json", str(path)]))["streams"]
                self.assertEqual(streams[0]["nb_read_frames"], "6", path)
                expected_audio = path.stem not in ("ffv1", "preview")
                self.assertEqual(any(s["codec_type"] == "audio" for s in streams), expected_audio, path)
                if path.suffix == ".mkv":
                    self.assertEqual(streams[0]["pix_fmt"], "gray16le")
                    self.assertEqual(streams[0]["codec_name"], "ffv1")

            paths = batch.publish(root, root / "outputs", dict(job, source=source))
            self.assertEqual(len(paths), 9)
            report = json.loads((root / "outputs/sync/input_sync.json").read_text())
            self.assertEqual(report["status"], "verified")
            self.assertEqual(report["mode"], "resampled_24fps")
            self.assertEqual(report["outputs"]["ffv1"]["file"], "input_depth.mkv")
            side = root / "outputs/stereo/input_stereo_RLF.json"
            self.assertEqual(json.loads(side.read_text())["output"], "input_stereo_RLF.mp4")

    def test_stereo_crop(self):
        export = worker.backend().export3d
        from rowan_d10 import rowan_inpaint
        # A horizontal ramp makes repeated edge columns easy to detect.
        rgb = np.broadcast_to(np.arange(200, dtype=np.uint8)[None, :, None], (100, 200, 3)).copy()
        far = np.zeros((100, 200), dtype=np.uint16)
        depth = dict(source=dict(path="ramp", width=200, height=100), fps="24", frames=1)
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(export, "_src_reader"), patch.object(export, "_depth_reader"),
              patch.object(export, "_frames", return_value=[(rgb, far)]),
              patch.object(export.video_io, "VideoWriter") as writer,
              patch.object(export, "_inpaint_model"), patch.object(rowan_inpaint, "Inpainter") as inp):
            writer.return_value.count = 1
            for mode, cross in (("stretch", False), ("inpaint", True)):
                writer.return_value.put.reset_mock()
                # Simulate a delayed inpaint result emitted at end of stream.
                def defer(left, right, *masks):
                    inp.return_value.flush.return_value = [(left, right, None)]
                    return []
                inp.return_value.push.side_effect = defer
                export.save_3d(depth, mode, str(Path(tmp) / mode), cross_eyed=cross,
                               strength=40, convergence=1, smooth=0, edge_x=0, edge_y=0,
                               dilate_out=0, dilate_in=0, long_side=0, inpaint_path=None,
                               inpaint_size=0, crf=16, use_audio=False)
                writer.return_value.put.assert_called_once()
                pair = writer.return_value.put.call_args.args[0]
                self.assertEqual(pair.shape, (100, 400, 3))
                first, second = np.split(pair[50, :, 0], 2)
                left, right = (second, first) if cross else (first, second)
                np.testing.assert_allclose(left[[0, -1]], [80, 199], atol=1)
                np.testing.assert_allclose(right[[0, -1]], [0, 119], atol=1)
                for eye in (left, right):
                    self.assertGreater(int(eye[10]) - int(eye[0]), 4)
                    self.assertGreater(int(eye[-1]) - int(eye[-11]), 4)
