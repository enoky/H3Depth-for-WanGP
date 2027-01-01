"""Shared by the WanGP process and the isolated inference interpreter."""
import os
import shutil
import sys
from pathlib import Path

DEFAULT_HOME = Path(__file__).resolve().parents[2] / "H3Depth"
# RunPod exports H3_HOME. Retain the previous fallback for manual pod launches.
if os.name != "nt" and not DEFAULT_HOME.exists() and Path("/workspace/H3Depth").is_dir():
    DEFAULT_HOME = Path("/workspace/H3Depth")
HOME = Path(os.getenv("H3_HOME", DEFAULT_HOME)).resolve()
MODELS = Path(os.getenv("H3_MODELS", HOME / "models")).resolve()
OUTPUT = Path(os.getenv("H3_OUTPUT", "outputs/H3Depth")).resolve()
PYTHON = Path(sys.executable)
NODES = HOME / "rowan_d10"
CAPTION = NODES / "cond_cache/h3_cond_02e8e740796e7871.pt"
INT8_VAE = "minimax_h3_video_vae_qkv_split_int8_convrot.safetensors"
BASE = {
    "unet": ("MiniMax-H3-Ref2VA-pruned_rank8_int8_convrot.safetensors",
             "MiniMax-H3-Ref2VA-pruned_rank8_bf16.safetensors"),
    "vae": (f"minimax_h3/{INT8_VAE}", INT8_VAE, "MiniMax-H3-video_vae_fp16.safetensors"),
}
WEIGHTS = {
    "lora": "loras/minimax_h3_depth_d10_step40000.safetensors",
    "head": "depth_heads/h3_depth_head_c_d10.safetensors",
    "2x": "depth_heads/h3_depth_head_2x_d10.safetensors",
    "inpaint": "rowan_inpaint/Rowan_High-Depth_Inpaint_v1-Medium.pth",
}
FORMATS = {
    "16-bit master · MKV": "ffv1",
    "RGB | depth · MP4": "compare",
    "Depth preview · MP4": "preview",
    "16-bit PNG sequence · ZIP": "png16",
    "Stereo · stretch fill": "stretch",
    "Stereo · Rowan inpaint": "inpaint",
    "Rowan3D · RGBD": "rgbd",
}


def model_paths(upscale, formats, decoder="Auto", saved=False):
    if saved:
        return {"inpaint": str(MODELS / WEIGHTS["inpaint"])} if "inpaint" in formats else {}
    # Resolve in the host, where the user’s active checkpoint roots are registered.
    from shared.utils import files_locator
    paths = {}
    for key, names in BASE.items():
        if key == "vae" and decoder != "Auto":
            names = names[:-1] if decoder == "INT8" else names[-1:]
        for name in names:
            path = files_locator.locate_file(name, error_if_none=False)
            if path:
                paths[key] = str(Path(path).absolute())
                break
    for key, path in WEIGHTS.items():
        if (key == "2x" and not upscale) or (key == "inpaint" and key not in formats):
            continue
        paths[key] = str(MODELS / path)
    return paths


def missing(upscale, formats, decoder="Auto", saved=False):
    paths = model_paths(upscale, formats, decoder, saved)
    errors = ["WanGP checkpoints · " + " or ".join(names)
              for key, names in BASE.items() if not saved and key not in paths]
    if not saved and "vae" not in paths and decoder != "Auto":
        errors.append(f"Selected {decoder} VAE unavailable. Choose Auto or install that checkpoint.")
    required = [PYTHON, NODES / "__init__.py", NODES / "export3d.py", *map(Path, paths.values())]
    if not saved:
        required.append(CAPTION)
    errors.extend(str(p) for p in required if not p.is_file() or not p.stat().st_size)
    return errors + [tool for tool in ("ffmpeg", "ffprobe") if not shutil.which(tool)]
