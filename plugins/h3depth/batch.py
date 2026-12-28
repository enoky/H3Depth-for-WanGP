"""Discover local videos and publish a completed worker's exports without overwriting files."""
import json
from itertools import count
from pathlib import Path

VIDEO_EXTENSIONS = set("""
.3g2 .3gp .asf .avi .divx .dv .f4v .flv .m2t .m2ts .m2v .m4v .mjpeg .mjpg
.mkv .mov .mp4 .mpe .mpeg .mpg .mts .mxf .ogv .rm .rmvb .ts .vob .webm .wmv .y4m
""".split())

# Worker filename stem, output directory, suffix, extensions.
EXPORTS = {
    "ffv1": ("ffv1", "depth", "depth", ("mkv",)),
    "compare": ("compare", "compare", "compare", ("mp4",)),
    "preview": ("preview", "preview", "preview", ("mp4",)),
    "png16": ("png16", "png16", "png16", ("zip",)),
    "stretch": ("stretch_3D_{}", "stereo", "stereo_{}", ("mp4", "json")),
    "inpaint": ("inpaint_3D_{}_inpaint", "inpaint", "inpaint_{}", ("mp4", "json")),
    "rgbd": ("rgbd_3D_RGBD", "rgbd", "rgbd", ("mp4", "json")),
}


def discover(input_dir, output_dir, formats):
    src, dest = (Path((value or "").strip()).expanduser() for value in (input_dir, output_dir))
    if not src.is_absolute() or not dest.is_absolute():
        raise ValueError("Enter absolute input and output folder paths on the WanGP server.")
    src, dest = src.resolve(), dest.resolve()
    if not src.is_dir():
        raise ValueError(f"Input folder does not exist: {src}")
    if src == dest:
        raise ValueError("Choose a different output folder.")
    videos = sorted((p for p in src.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS
                     and not p.is_symlink() and p.is_file()), key=lambda p: (p.name.casefold(), p.name))
    if not videos:
        raise ValueError(f"No supported videos found directly in {src}")
    for directory in ["logs", "sync", *(EXPORTS[kind][1] for kind in formats)]:
        folder = dest / directory
        if folder.is_symlink() or folder == src:
            raise ValueError(f"Choose another output folder to avoid writing through {folder}")
        folder.mkdir(parents=True, exist_ok=True)
    return videos, dest


def publish(work, dest, job):
    """Reserve all names for one video together, including matching JSON sidecars."""
    source = Path(job["source"])
    layout = "RLF" if job["cross"] else "LRF"
    parts = []
    media = {}
    for kind in dict.fromkeys(job["formats"]):
        raw, directory, suffix, extensions = EXPORTS[kind]
        folder = dest / directory
        folder.mkdir(parents=True, exist_ok=True)
        if folder.is_symlink():
            raise ValueError(f"Refusing to publish through a symlink: {folder}")
        for ext in extensions:
            path = work / f"{raw.format(layout)}.{ext}"
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Missing or empty export: {path.name}")
            if ext != "json":
                media[len(parts)] = kind
            parts.append((path, folder, f"_{suffix.format(layout)}.{ext}"))

    report = work / "sync.json"
    if report.exists():
        folder = dest / "sync"
        folder.mkdir(parents=True, exist_ok=True)
        if folder.is_symlink():
            raise ValueError(f"Refusing to publish through a symlink: {folder}")
        parts.append((report, folder, "_sync.json"))

    for number in count(1):
        stem = source.stem if number == 1 else f"{source.stem}_{number}"
        reserved = []
        complete = False
        try:
            for _, folder, suffix in parts:
                target = folder / (stem + suffix)
                try:
                    target.touch(exist_ok=False)
                except FileExistsError:
                    break
                reserved.append(target)
            else:
                for (path, _, _), target in zip(parts, reserved):
                    if path.suffix == ".json":
                        data = json.loads(path.read_text())
                        if path == report:
                            data["source"]["file"] = source.name
                            for index, kind in media.items():
                                data["outputs"][kind]["file"] = reserved[index].name
                        else:
                            data.update(input=source.name, output=target.with_suffix(".mp4").name)
                        path.write_text(json.dumps(data, indent=2))
                    path.replace(target)
                complete = True
                return reserved
        finally:
            if not complete:
                for target in reserved:
                    target.unlink(missing_ok=True)
