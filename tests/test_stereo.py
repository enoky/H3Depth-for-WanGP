"""Regression tests for Rowan's Hugging Face features without network or CUDA."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np
import torch

from plugins.h3depth import worker, stereo


class StereoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_download_and_visual_conversion(self):
        data = BytesIO()
        torch.save({"state_dict": {"module.visual.proj": torch.ones(3), "text": torch.zeros(3)}}, data)
        raw = data.getvalue()
        spec = ("test", len(raw), hashlib.sha256(raw).hexdigest())
        with patch.object(stereo, "MODELS", {stereo.CLIP: spec}), patch.object(
                stereo, "urlopen", return_value=BytesIO(raw)) as get:
            for _ in range(2):
                stereo.ensure_models(self.root, Mock())
            get.assert_called_once()
        result = torch.load(self.root / stereo.CLIP, weights_only=True)
        self.assertEqual(list(result), ["proj"])
        self.assertEqual(result["proj"].dtype, torch.float16)

    def test_corrupt_download(self):
        with patch.object(stereo, "urlopen", return_value=BytesIO(b"bad")):
            with self.assertRaisesRegex(ValueError, "checksum"):
                stereo.ensure_models(self.root, Mock())
        self.assertFalse(list(self.root.iterdir()))

    def test_eye_order_and_audio(self):
        src = self.root / "test_stereo_LRF.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                        "color=black:s=128x64:r=24,drawbox=x=64:w=64:h=64:c=white:t=fill",
                        "-f", "lavfi", "-i", "sine", "-t", "0.25", str(src)], check=True)
        out = stereo.swap(str(src), self.root, 16)
        self.assertTrue(out.endswith("_RLF.mp4"))
        self.assertTrue(src.is_file())
        streams = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-of", "json",
                                                      "-show_streams", out]))["streams"]
        self.assertEqual([s["codec_type"] for s in streams], ["video", "audio"])
        self.assertEqual(int(streams[0]["nb_frames"]), 6)
        data = subprocess.check_output(["ffmpeg", "-v", "error", "-i", out, "-frames:v", "1",
                                        "-pix_fmt", "gray", "-f", "rawvideo", "-"])
        row = np.frombuffer(data, np.uint8)[:128]
        self.assertGreater(row[10], 240)
        self.assertLess(row[-10], 15)

    def test_auto_crop_uses_peak_of_clip(self):
        export = worker.backend().export3d
        if not hasattr(export, "analyse_auto3d"):
            self.skipTest("Requires Hugging Face tools")
        rgb = np.zeros((100, 200, 3), dtype=np.uint8)
        gray = np.zeros((100, 200), dtype=np.uint16)
        depth = dict(source=dict(path="clip", width=200, height=100), fps="24", frames=2)
        with (patch.object(export, "_src_reader"), patch.object(export, "_depth_reader"),
              patch.object(export, "_frames", return_value=[(rgb, gray)] * 2),
              patch.object(export.video_io, "VideoWriter") as writer):
            writer.return_value.count = 2
            export.save_3d(depth, "stretch", str(self.root / "clip"), cross_eyed=False,
                           strength=5, convergence=.5, smooth=0, edge_x=0, edge_y=0,
                           dilate_out=0, dilate_in=0, long_side=0, inpaint_path=None,
                           inpaint_size=0, crf=16, use_audio=False,
                           auto=dict(strength=[5, 8], range=[1, .5], convergence=[.5, 1]))
            self.assertEqual(writer.return_value.put.call_count, 2)
        settings = json.loads((self.root / "clip_3D_LRF.json").read_text())["settings"]
        self.assertEqual(settings["crop_per_side_px"], dict(horizontal=16, vertical=8))

    def test_auto_modes(self):
        if not hasattr(worker.backend().export3d, "analyse_auto3d"):
            self.skipTest("Requires Hugging Face tools")
        from rowan_d10.auto3d import solve
        m = dict(n=4, cuts=[0, 2], at=np.arange(4), far=np.zeros(4), near=np.ones(4),
                 close=np.array([0, 0, 1, 1]), subj=np.full(4, .2), edge=np.full(4, .7),
                 focus=None, sure=None)
        for mode in ("per shot", "follow", "never jumps"):
            result = solve(m, 24, lo=1, typical=5, hi=8, convergence=.5, mode=mode, guard=True)
            self.assertTrue(np.all(result["convergence"] >= .699))
            if mode == "per shot":
                np.testing.assert_allclose(result["strength"], [1, 1, 8, 8])

    @torch.inference_mode()
    def test_fast_head_equivalence(self):
        if not hasattr(worker.backend().export3d, "analyse_auto3d"):
            self.skipTest("Requires Hugging Face tools")
        from rowan_d10.depth_head import DepthHead
        from rowan_d10.fast_head import FastHead
        model = DepthHead(dim=8, c0=8, c1=8, widths=(8, 8, 8, 8)).eval()
        model.out.weight.normal_(std=.01)
        args = torch.randn(1, 8, 8), 2, 2, 2, torch.rand(1, 1, 8, 32, 32)
        fast = FastHead(model, torch.device("cpu"), torch.float32)
        torch.testing.assert_close(fast(*args), model(*args), atol=1e-5, rtol=1e-5)
