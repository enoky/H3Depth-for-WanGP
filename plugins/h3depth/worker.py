"""Isolated WanGP inference for one clip or a sequence sharing the same weights."""
import gc
import json
from pathlib import Path
import shutil
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve()
    sys.path[:0] = [str(root.parent), str(root.parents[2])]
    import settings as cfg
    import native, frame_sync
else:
    from . import settings as cfg, native, frame_sync


def backend(cpu=False):
    sys.path.insert(0, str(cfg.HOME))
    import rowan_d10 as h3
    if cpu:
        import torch
        from models.minimax_h3.minimax_h3_main import _load_transformer, _load_video_vae
        cond, = torch.load(cfg.CAPTION, map_location="cpu", weights_only=True)
        if cond[0].shape[-1] != 5120 or cond[1]["minimax_token_tags"].numel() != cond[0].shape[1]:
            raise ValueError("Invalid D10 conditioning cache")
        print("WanGP MiniMax H3 loaders, Rowan D10 and cached caption loaded.")
    return h3


def status(message):
    print("H3> " + message, flush=True)


def progress(i, n, info=None):
    if info or i % 32 == 0:
        stage = (info or {}).get("stage", "")
        status(f"{stage} {i} / {n or '?'} frames".strip())


def export(h3, depth, job, dest):
    outputs = {}
    for kind in job["formats"]:
        status(f"Writing {kind}")
        base = str(dest / kind)
        if kind in ("stretch", "inpaint", "rgbd"):
            paths = h3.export3d.save_3d(
                depth, kind, base, cross_eyed=job["cross"], strength=job["strength"],
                convergence=job["convergence"], smooth=1.0, edge_x=2, edge_y=2,
                dilate_out=1, dilate_in=0, long_side=job["size3d"],
                inpaint_path=str(cfg.MODELS / cfg.WEIGHTS["inpaint"]) if kind == "inpaint" else None,
                inpaint_size=1280, crf=16, use_audio=job["audio"], progress=progress)
        else:
            audio = job["audio"] if kind == "compare" else job.get("depth_audio", False)
            paths = h3.export3d.save_depth(depth, kind, base, job["invert"], audio,
                                           progress=progress, debug=job["debug"])
            if kind == "png16":
                shutil.make_archive(base, "zip", base)
                shutil.rmtree(base)
                paths = [base + ".zip"]
        outputs[kind] = Path(paths[0])
    return outputs


def validate(job):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for H3Depth.")
    # Validate the headers before the 21 GB model starts loading.
    from safetensors import safe_open
    for key, path in job["paths"].items():
        if key == "inpaint":
            continue
        try:
            with safe_open(path, framework="pt") as weights:
                if not weights.keys():
                    raise ValueError("empty tensor file")
        except Exception as exc:
            raise ValueError(f"Invalid or incomplete model {path}: {exc}") from exc


def load_video(h3, job):
    if not getattr(h3.video_io, "FRAME_EXACT", False):
        raise RuntimeError("Update the D10 reader. Run prepare_rowan.py with your H3Depth folder.")
    return h3.H3LoadVideo().load("", job["start"], job["end"], job["rate"],
                                  path_override=job["source"])["result"][0]


def infer(h3, pipe, video, job, dest):
    import torch
    # Rowan stores per-clip timing and per-window tokens in this mapping.
    clip = pipe.copy()
    if job["reuse"]:
        # The optional 2x pass calls release before upscaling. Free VRAM
        # without destroying the MMGP manager needed for the next clip.
        clip["release"] = pipe["park"]
    with torch.inference_mode():
        return h3.long_video.run_depth(
            clip, video, job["size"], job["window"], job["context"], job["seed"],
            str(dest / "working.mkv"), progress=progress, blend=job["blend"],
            per_latent=job["packing"], sensitivity=job["sensitivity"])


def finish(h3, depth, job, dest):
    import torch
    status("Counting source frames")
    src = depth["source"]
    source = frame_sync.probe(src["path"], src["start"], src["duration"])
    if not src["resample"]:
        depth["video_seconds"] = float(source[2])
    cached = getattr(h3.export3d, "_INPAINT_MODELS", {})
    with torch.inference_mode():
        for model in cached.values():
            model.to("cuda")
        outputs = export(h3, depth, job, dest)
        for model in cached.values():
            model.cpu()
        Path(depth["path"]).unlink()
    status("Verifying exported frames and timestamps")
    report = frame_sync.validate(depth, outputs, source, dest)
    if report["errors"]:
        status(report["errors"][0])
        return
    status(f'Verified {depth["frames"]} frames at {depth["width"]} × {depth["height"]}')


def serve(h3, request, requests=None):
    import torch
    job = json.loads(request.read_text())
    video = load_video(h3, job)
    validate(job)
    memory = job["memory"]
    paths = job["paths"]
    status(f'Loading WanGP Ref2VA Pruned and D10 · profile {memory["profile"]:g}')
    with native.pipeline(h3, paths, cfg.CAPTION, memory) as pipe:
        if requests is not None:
            while True:
                depth = infer(h3, pipe, video, job, request.parent)
                if pipe["up2x"] is None:
                    pipe["park"]()
                finish(h3, depth, job, request.parent)
                del depth, video
                gc.collect()
                torch.cuda.empty_cache()
                request.with_suffix(".done").touch()
                line = next(requests, None)
                if not line:
                    return
                request = Path(json.loads(line))
                job = json.loads(request.read_text())
                if job["paths"] != paths or job["memory"] != memory or not job["reuse"]:
                    raise ValueError("A batch worker cannot switch models or memory profiles.")
                status("Reusing WanGP Ref2VA Pruned and D10")
                video = load_video(h3, job)
        depth = infer(h3, pipe, video, job, request.parent)
    del pipe
    finish(h3, depth, job, request.parent)


if __name__ == "__main__":
    args, sys.argv = sys.argv[1:], [__file__]
    if args == ["--check"]:
        backend(cpu=True)
    else:
        request = Path(args[0])
        options = json.loads(request.read_text()).get("startup")
        if options:
            from shared.cuda_memory import apply_startup_settings
            apply_startup_settings([__file__, *options], "wgp_config.json")
        serve(backend(), request, sys.stdin if args[1:] == ["--batch"] else None)
