"""WanGP writer for Rowan's rgbd-v2 layout, absent from the Hugging Face nodes."""
from fractions import Fraction
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import export3d as ex


def layout(w, h):
    vertical = w >= h
    fw, fh = w // 4, h // 4
    dx, dy = (0, h) if vertical else (w, 0)
    width, height = (w, 2*h + 2*fh) if vertical else (2*w + 2*fw, h)
    rects = {"colour": [0, 0, w, h], "depth": [dx, dy, w, h],
             "fine_a": [2*dx, 2*dy, fw, fh], "fine_b": [2*dx + fw, 2*dy, fw, fh],
             "strip": [0, height, width, 16]}
    return dict(size=[width, height + 16], orient="v" if vertical else "h",
                bg=False, back=False, fine=True, rects=rects, strip=16, block=16, fine_period=24.0)


def write_rgbd(depth, base, w, h, prep, audio, settings, crf, progress):
    start = time.perf_counter()
    fps, count = Fraction(depth["fps"]), depth["frames"]
    video, side = base + "_3D_RGBD.mp4", base + "_3D_RGBD.json"
    tiles = layout(w, h)
    width, height = tiles["size"]
    strength = settings["strength_pct"]
    conv = min(settings["convergence"], 1 / max(strength, 1e-6))
    # A constant parallax range keeps the strip and depth scale stable across cuts.
    far = strength * conv / 100
    span = max(strength / 100, 0.001)
    values = [far - span + .5, far + .5, min(strength, 9.99) / 10, 0, far + .5]
    digits = "".join(f"{round(v * 65535):04x}" for v in values)
    strip = np.repeat([17 * int(d, 16) for d in digits], 16)
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[-16:, :len(strip)] = strip[:width, None]
    writer = ex.video_io.VideoWriter(video, width, height, fps, kind="h264", crf=crf, **audio)

    def gray(tile, pixels):
        x, y, tw, th = tiles["rects"][tile]
        frame[y:y+th, x:x+tw] = pixels.round().byte().cpu().numpy()[..., None]

    try:
        with ex._src_reader(depth, w, h) as src, ex._depth_reader(depth) as dr, torch.inference_mode():
            for i, (rgb, raw) in enumerate(ex._frames(count, src, dr)):
                frame[:h, :w] = rgb
                code = (1 - prep(raw) * (strength / 100 / span)).clamp(0, 1) * 255
                gray("depth", code[0, 0])
                wave = F.interpolate(code, size=(h // 4, w // 4), mode="area")[0, 0] / 24
                for name, phase in (("fine_a", 0), ("fine_b", .25)):
                    gray(name, 510 * (.5 - ((wave + phase).frac() - .5).abs()))
                writer.put(frame.copy())
                if progress and i % 8 == 0:
                    progress(i, count)
        writer.close()
    except BaseException:
        writer.abort()
        raise
    info = dict(input=depth["source"]["path"], output=video, frames=writer.count, fps=float(fps),
                processing_size=[w, h], seconds=round(time.perf_counter() - start, 1),
                format="rgbd-v2", rgbd=tiles, source="WanGP H3Depth",
                settings=dict(settings, convergence_rgbd=conv, output="rgbd"))
    with open(side, "w", encoding="utf-8") as stream:
        json.dump(info, stream, indent=1)
    return [video, side]
