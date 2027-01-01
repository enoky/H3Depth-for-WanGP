"""Discover local videos and publish a completed worker's exports without overwriting files."""
import hashlib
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


def digest(path, cancel=None):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            if cancel is not None and cancel.is_set():
                return None
            sha.update(chunk)
    return sha.hexdigest()


def signature(job, source, version, cancel):
    """Fingerprint the input and rendering options, ignoring scheduling choices."""
    options = {key: value for key, value in job.items()
               if key not in {"resume", "reuse", "startup", "memory", "paths", "formats"}}
    options["fast_head"] = job.get("memory", {}).get("fast_head", True)
    options["formats"] = sorted(job["formats"])
    if job.get("master"):
        options["master_sha256"] = digest(Path(job["master"]), cancel)
    models = {}
    for key, path in job.get("paths", {}).items():
        stat = Path(path).stat()
        models[key] = (str(path), stat.st_size, stat.st_mtime_ns)
    payload = [version, str(source.resolve()), digest(source, cancel), options, models]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def verified_reports(dest):
    index = {}
    folder = dest / "sync"
    if folder.is_symlink():
        return index
    for path in folder.glob("*_sync.json"):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            if report["status"] == "verified" and report["errors"] == []:
                index.setdefault(report["resume"]["signature"], []).append((path, report))
        except (OSError, ValueError, TypeError, KeyError):
            continue  # Older, damaged and incomplete reports are never proof of completion.
    return index


def completed(index, dest, job, key, cancel):
    """Derive paths from the export schema, never from untrusted JSON filenames."""
    layout = "RLF" if job["cross"] else "LRF"
    for path, report in index.get(key, []):
        stem = path.name.removesuffix("_sync.json")
        try:
            frames = report["expected_frames"]
            if not (frames > 0 and frames == report["generated_frames"] == report["decoded_frames"]):
                continue
            hashes = report["resume"]["files"]
            expected = []
            for kind in job["formats"]:
                _, folder, suffix, extensions = EXPORTS[kind]
                if report["outputs"][kind]["frames"] != frames:
                    break
                for ext in extensions:
                    expected.append(dest / folder / f"{stem}_{suffix.format(layout)}.{ext}")
            else:
                if all(not f.parent.is_symlink() and not f.is_symlink() and f.is_file()
                       and f.stat().st_size and digest(f, cancel) == hashes[f.relative_to(dest).as_posix()]
                       for f in expected):
                    return path
        except (KeyError, TypeError, OSError):
            continue
    return None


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
                            if job.get("signature") and data.get("status") == "verified" and not data["errors"]:
                                # The report is published last, after media and sidecars.
                                hashes = {f.relative_to(dest).as_posix(): digest(f) for f in reserved[:-1]}
                                data["resume"] = {"signature": job["signature"], "files": hashes}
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
