"""One job per process in the WanGP Python environment."""
import json
from pathlib import Path
import shutil
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve()
    sys.path[:0] = [str(root.parent), str(root.parents[2])]
    import settings as cfg
    import native
else:
    from . import settings as cfg, native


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
    for kind in job["formats"]:
        status(f"Writing {kind}")
        base = str(dest / kind)
        if kind in ("stretch", "inpaint", "rgbd"):
            h3.export3d.save_3d(
                depth, kind, base, cross_eyed=job["cross"], strength=job["strength"],
                convergence=job["convergence"], smooth=1.0, edge_x=2, edge_y=2,
                dilate_out=1, dilate_in=0, long_side=job["size3d"],
                inpaint_path=str(cfg.MODELS / cfg.WEIGHTS["inpaint"]) if kind == "inpaint" else None,
                inpaint_size=1280, crf=16, use_audio=job["audio"], progress=progress)
        else:
            h3.export3d.save_depth(depth, kind, base, job["invert"], job["audio"],
                                   progress=progress, debug=job["debug"])
            if kind == "png16":
                shutil.make_archive(base, "zip", base)
                shutil.rmtree(base)


def run(h3, job, dest):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for H3Depth.")
    video = h3.H3LoadVideo().load("", job["start"], job["end"], job["rate"],
                                  path_override=job["source"])["result"][0]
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
    status("Loading WanGP Ref2VA Pruned and D10")
    with native.pipeline(h3, job["paths"], cfg.CAPTION) as pipe, torch.inference_mode():
        depth = h3.long_video.run_depth(
            pipe, video, job["size"], job["window"], job["context"], job["seed"],
            str(dest / "working.mkv"), progress=progress, blend=job["blend"],
            per_latent=job["packing"], sensitivity=job["sensitivity"])
    del pipe
    with torch.inference_mode():
        export(h3, depth, job, dest)
        Path(depth["path"]).unlink()
    status(f'{depth["frames"]} frames at {depth["width"]} × {depth["height"]}')


if __name__ == "__main__":
    args, sys.argv = sys.argv[1:], [__file__]
    if args == ["--check"]:
        backend(cpu=True)
    else:
        request = Path(args[0])
        job = json.loads(request.read_text())
        run(backend(), job, request.parent)
