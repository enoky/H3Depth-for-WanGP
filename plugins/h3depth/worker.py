"""One job per process. ComfyUI is used as a library, without a server."""
import json
from pathlib import Path
import shutil
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import settings as cfg
else:
    from . import settings as cfg


def backend(cpu=False):
    sys.path[:0] = [str(cfg.HOME / "ComfyUI"), str(cfg.NODES.parent)]
    sys.argv = [__file__] + (["--cpu"] if cpu else [])
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes  # initialize Comfy before loading H3
    import folder_paths
    import comfy.ldm.minimax.vae
    from comfy_extras.nodes_custom_sampler import Guider_Basic

    for folder in {path.split("/")[0] for path in cfg.WEIGHTS.values()}:
        folder_paths.add_model_folder_path(folder, str(cfg.MODELS / folder), is_default=True)
    if not cfg.NODES.is_dir():
        if cpu:
            print("ComfyUI ready. H3Depth nodes still required.")
            return
        raise FileNotFoundError(cfg.NODES)
    from h3_depth_tools import nodes_video as h3
    if cpu:
        h3.long_video.text_conditioning(h3.long_video.PROMPT, h3.TEXT_ENCODER)
        print("ComfyUI, H3Depth nodes and cached caption loaded.")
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
    import comfy.model_management as mm
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for H3Depth.")
    video = h3.H3LoadVideo().load("", job["start"], job["end"], job["rate"],
                                  path_override=job["source"])["result"][0]
    # Validate the headers before the 21 GB model starts loading.
    from safetensors import safe_open
    for key, path in cfg.WEIGHTS.items():
        if key == "inpaint" or (key == "2x" and not job["upscale"]):
            continue
        try:
            with safe_open(str(cfg.MODELS / path), framework="pt") as weights:
                if not weights.keys():
                    raise ValueError("empty tensor file")
        except Exception as exc:
            raise ValueError(f"Invalid or incomplete model {path}: {exc}") from exc
    names = {k: Path(v).name for k, v in cfg.WEIGHTS.items()}
    status("Loading MiniMax H3 and D10")
    pipe, = h3.H3DepthModelLoader().load(
        names["unet"], names["lora"], names["vae"], names["head"], h3.CACHED_CAPTION,
        names["2x"] if job["upscale"] else "off")
    with torch.inference_mode():
        depth = h3.long_video.run_depth(
            pipe, video, job["size"], job["window"], job["context"], job["seed"],
            str(dest / "working.mkv"), progress=progress, blend=job["blend"],
            per_latent=job["packing"], sensitivity=job["sensitivity"])
        del pipe
        mm.unload_all_models()
        mm.soft_empty_cache()
        export(h3, depth, job, dest)
        Path(depth["path"]).unlink()
    status(f'{depth["frames"]} frames at {depth["width"]} × {depth["height"]}')


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        backend(cpu=True)
    else:
        request = Path(sys.argv[1])
        job = json.loads(request.read_text())
        run(backend(), job, request.parent)
