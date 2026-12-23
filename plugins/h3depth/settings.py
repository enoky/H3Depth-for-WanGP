"""Shared by the WanGP process and the isolated inference interpreter."""
import os
import shutil
from pathlib import Path

HOME = Path(os.getenv("H3_HOME", "/workspace/H3Depth")).resolve()
MODELS = Path(os.getenv("H3_MODELS", HOME / "models")).resolve()
OUTPUT = Path(os.getenv("H3_OUTPUT", "outputs/H3Depth")).resolve()
PYTHON = Path(os.getenv("H3_PYTHON", "/opt/wangp/h3env/bin/python"))
NODES = HOME / "custom_nodes/h3_depth_tools"
CAPTION = NODES / "cond_cache/h3_cond_02e8e740796e7871.pt"
WEIGHTS = {
    "unet": "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "vae": "vae/minimax_h3_video_vae_fp16.safetensors",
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


def missing(upscale, formats):
    required = [PYTHON, HOME / "ComfyUI/nodes.py", NODES / "nodes_video.py", CAPTION]
    for key, path in WEIGHTS.items():
        if key == "2x" and not upscale or key == "inpaint" and key not in formats:
            continue
        required.append(MODELS / path)
    errors = [str(p) for p in required if not p.is_file() or not p.stat().st_size]
    return errors + [tool for tool in ("ffmpeg", "ffprobe") if not shutil.which(tool)]
