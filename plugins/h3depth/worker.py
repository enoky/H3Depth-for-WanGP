"""Isolated WanGP inference for one clip or a sequence sharing the same weights."""
from contextlib import nullcontext
from fractions import Fraction
import gc
import json
from pathlib import Path
import shutil
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve()
    sys.path[:0] = [str(root.parent), str(root.parents[2])]
    import settings as cfg
    import native, frame_sync, stereo
else:
    from . import settings as cfg, native, frame_sync, stereo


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


def phase(action, window, total, packing):
    detail = f" · {packing:.2f}× packing" if packing is not None else ""
    status(f"{action} · window {window}/{total}{detail}")


progress.phase = phase


def auto_settings(exporter, depth, job):
    if not (job.get("auto_strength") or job.get("auto_convergence")):
        return {}
    status("Measuring shots and subject depth")
    # MMGP may leave CUDA as the default device between batch items.
    # Rowan creates CPU checkpoint modules and explicitly moves them to the GPU.
    import torch
    with torch.device("cpu"):
        result = exporter.analyse_auto3d(
            depth, progress, model_dir=cfg.MODELS / "h3_auto3d", lo=job["lo"], hi=job["hi"],
            typical=job["strength"], convergence=job["convergence"], mode=job["mode"],
            stability=job["stability"], guard=job["guard"])
    keys = ["at", "focus", "sure"]
    if job["auto_strength"]:
        keys.extend(["strength", "range"])
    if job["auto_convergence"]:
        keys.append("convergence")
    status(f"Auto 3D · {len(result['cuts'])} shot(s)")
    return {key: result[key] for key in keys}


def export(h3, depth, job, dest):
    auto = auto_settings(h3.export3d, depth, job)
    debug = list(job.get("overlays", []))
    if job["debug"]:
        debug.append("latents")
    modern = hasattr(h3.export3d, "analyse_auto3d")
    options = dict(auto=auto, debug=debug) if modern else {}
    compare = {}
    if modern and debug and "compare" in job["formats"]:
        compare["stereo"] = h3.export3d.StereoDebug(
            debug, auto, job["strength"], job["convergence"], depth["height"])
    edge = job.get("edge", 2)
    outputs = {}
    for kind in job["formats"]:
        status(f"Writing {kind}")
        base = str(dest / kind)
        if kind in ("stretch", "inpaint", "rgbd"):
            paths = h3.export3d.save_3d(
                depth, kind, base, cross_eyed=job["cross"], strength=job["strength"],
                convergence=job["convergence"], smooth=job.get("smooth", 1.0), edge_x=edge, edge_y=edge,
                dilate_out=job.get("grow", 1), dilate_in=job.get("shrink", 0), long_side=job["size3d"],
                inpaint_path=str(cfg.MODELS / cfg.WEIGHTS["inpaint"]) if kind == "inpaint" else None,
                inpaint_size=job.get("inpaint_size", 1280), crf=job.get("crf", 16),
                use_audio=job["audio"], progress=progress, **options)
        else:
            audio = job["audio"] if kind == "compare" else job.get("depth_audio", False)
            paths = h3.export3d.save_depth(depth, kind, base, job["invert"], audio,
                                           progress=progress, debug=debug if modern else job["debug"], **compare)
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
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    status(f"Torch {torch.__version__} · CUDA {torch.version.cuda} · {gpu.name} · {gpu.total_memory / 2**30:.1f} GiB")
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
    video = h3.H3LoadVideo().load("", job["start"], job["end"], job["rate"],
                                  path_override=job["source"])["result"][0]
    if job.get("dimensions"):
        video["size"] = job["dimensions"]
    return video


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


def saved_master(h3, src, job):
    """Read an existing master without passing it through the inference pipeline."""
    path = job["master"]
    if not job["formats"] or set(job["formats"]) - {"stretch", "inpaint"}:
        raise ValueError("A saved depth master supports only SBS exports.")
    status(f"Checking saved depth {Path(path).name} against source frames")
    info = h3.video_io.probe(path)
    if info.get("pix_fmt") != "gray16le":
        raise ValueError("Use the 16-bit gray16le depth MKV, not a preview or comparison.")
    source = frame_sync.probe(src["path"], src["start"], src["duration"])
    _, times, _ = frame_sync.probe(path)
    expected = source[1]
    if src["resample"]:
        # Count the same FFmpeg fps filter used to generate the original depth.
        with h3.video_io.FrameReader(src["path"], 2, 2, start=src["start"],
                                     duration=src["duration"], fps=Fraction(24)) as reader:
            expected = [Fraction(i, 24) for i, _ in enumerate(reader)]
    if len(expected) != len(times):
        raise ValueError(f"Source has {len(expected)} frames but depth has {len(times)}. "
                         "Check the clip, start/end and frame rate.")
    for i, (a, b) in enumerate(zip(expected, times), 1):
        if abs(a - b) > frame_sync.TOLERANCE:
            raise ValueError(f"Depth timestamp mismatch at frame {i}. Check the clip and frame rate.")
    src["decoded_frames"] = len(times)
    depth = dict(path=path, width=info["width"], height=info["height"], frames=len(times),
                 fps=src["fps"], source=src)
    return depth, source


def finish(h3, depth, job, dest, source=None):
    import torch
    src = depth["source"]
    if source is None:
        status("Counting source frames")
        source = frame_sync.probe(src["path"], src["start"], src["duration"])
    if not src["resample"]:
        depth["video_seconds"] = float(source[2])
    cached = getattr(h3.export3d, "_INPAINT_MODELS", {})
    with torch.inference_mode():
        for model in cached.values():
            model.to("cuda" if torch.cuda.is_available() else "cpu")
        outputs = export(h3, depth, job, dest)
        for model in cached.values():
            model.cpu()
        # Only a working file created by infer() belongs to this job.
        if not job.get("master") and Path(depth["path"]) == dest / "working.mkv":
            (dest / "working.mkv").unlink()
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
    saved = bool(job.get("master"))
    memory = job["memory"]
    paths = job["paths"]
    if not saved:
        validate(job)
    if job.get("auto_strength") or job.get("auto_convergence"):
        stereo.ensure_models(cfg.MODELS / "h3_auto3d", status)
    if saved:
        status("Rendering SBS from saved depth · H3 inference disabled")
        context = nullcontext()
    else:
        status(f'Loading WanGP Ref2VA Pruned and D10 · profile {memory["profile"]:g}')
        context = native.pipeline(h3, paths, cfg.CAPTION, memory)
    with context as pipe:
        while True:
            if saved:
                depth, source = saved_master(h3, video, job)
                finish(h3, depth, job, request.parent, source)
            else:
                depth = infer(h3, pipe, video, job, request.parent)
                if requests is None:
                    break  # Release GPU resources before exporting a single clip.
                if pipe["up2x"] is None:
                    pipe["park"]()
                finish(h3, depth, job, request.parent)
            if requests is None:
                return
            del depth, video
            gc.collect()
            torch.cuda.empty_cache()
            request.with_suffix(".done").touch()
            line = next(requests, None)
            if not line:
                return
            request = Path(json.loads(line))
            job = json.loads(request.read_text())
            if (job["paths"] != paths or job["memory"] != memory or not job["reuse"]
                    or bool(job.get("master")) != saved):
                raise ValueError("A batch worker cannot switch models, modes or memory profiles.")
            if not saved:
                status("Reusing WanGP Ref2VA Pruned and D10")
            video = load_video(h3, job)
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
