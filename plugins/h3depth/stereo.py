"""Optional Rowan Auto 3D weights and standalone SBS conversion."""
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.request import urlopen
from uuid import uuid4

CLIP = "clip_vitb32_laion400m_visual_fp16.pth"
SOD = "iw3_sod_v1.pth"
MODELS = {
    SOD: ("https://github.com/nagadomi/nunif/releases/download/0.0.0/iw3_sod_v1_20260125.pth",
          4843951, "aa2a5b590c9458ff32d595ad2414cbbef0a7f52afd2fc0b51d2ef8b0606f043c"),
    CLIP: ("https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/"
           "vit_b_32-quickgelu-laion400m_e32-46683a32.pt",
           605159845, "46683a32721d5c68911153698992361285d20ca690bb4f317c11e45c03d798fa"),
}


def ensure_models(folder, status):
    import torch
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, size, sha) in MODELS.items():
        target = folder / name
        if target.is_file() and target.stat().st_size:
            continue
        status(f"Downloading Auto 3D model {name}")
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            raw = Path(temp) / "weights"
            digest = hashlib.sha256()
            with urlopen(url, timeout=90) as response, raw.open("wb") as out:
                threshold = 10
                while block := response.read(1024 * 1024):
                    if out.tell() + len(block) > size:
                        raise ValueError(f"Oversized Auto 3D download for {name}")
                    digest.update(block)
                    out.write(block)
                    if out.tell() * 100 >= threshold * size:
                        status(f"Downloading {name} · {threshold}%")
                        threshold += 10
            if raw.stat().st_size != size or digest.hexdigest() != sha:
                raise ValueError(f"Invalid Auto 3D checksum for {name}")
            if name == CLIP:
                state = torch.load(raw, map_location="cpu", weights_only=True)
                visual = {key.removeprefix("module.")[7:]: tensor.half()
                          for key, tensor in state.get("state_dict", state).items()
                          if key.removeprefix("module.").startswith("visual.")}
                if not visual:
                    raise ValueError("Missing OpenCLIP visual weights")
                torch.save(visual, raw)
            raw.replace(target)


def swap(source, output, crf):
    """Reorder an existing full side-by-side video without running depth inference."""
    if not source or not Path(source).is_file():
        raise ValueError("Choose a side-by-side video.")
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width", "-of", "csv=p=0", source], text=True).splitlines()
    if not probe:
        raise ValueError("No video stream found.")
    width = int(probe[0])
    if width % 4:
        raise ValueError("Each eye must have an even width for 4:2:0 output.")
    stem, count = re.subn(r"_(LRF|RLF)(?=_|$)", lambda m: "_RLF" if m[1] == "LRF" else "_LRF",
                          Path(source).stem, count=1)
    dest = output / "swapped" / uuid4().hex
    dest.mkdir(parents=True)
    out = dest / (stem + ("" if count else "_swapped") + ".mp4")
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", source,
                        "-filter_complex", "[0:v:0]split[a][b];[a]crop=iw/2:ih:iw/2:0[r];"
                        "[b]crop=iw/2:ih:0:0[l];[r][l]hstack[v]", "-map", "[v]", "-map", "0:a?",
                        "-c:a", "copy", "-c:v", "libx264", "-crf", str(max(0, int(crf)-2)),
                        "-vsync", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                       check=True, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as exc:
        out.unlink(missing_ok=True)
        raise ValueError(exc.stderr.decode(errors="replace")[-500:]) from exc
    return str(out)
