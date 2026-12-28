"""Optional, checksum-pinned installer for Rowan's D10 release on RunPod, Linux and Windows."""
import hashlib
import json
from http.client import HTTPException
import os
from pathlib import Path
import time
import sys
import tempfile
from urllib.request import Request, urlopen
import zipfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = "H3Depth_D10_ComfyUI.zip"
RELEASE = json.loads((ROOT / "d10_release.json").read_text())
LEGACY = json.loads((ROOT / "d10_legacy.json").read_text())
URL = f"https://huggingface.co/Rowan3D/H3Depth/resolve/{RELEASE['revision']}/{ARCHIVE}"
CHUNK = 1024 * 1024


def digest(stream, output=None):
    sha = hashlib.sha256()
    for block in iter(lambda: stream.read(CHUNK), b""):
        sha.update(block)
        if output is not None:
            output.write(block)
    return sha.hexdigest()


def matches(path, expected):
    if not path.is_file() or path.stat().st_size != expected["size"]:
        return False
    with path.open("rb") as stream:
        return digest(stream) == expected["sha256"]


def fetch(archive):
    """Resume interrupted transfers and publish only the pinned Hugging Face ZIP."""
    part = archive.with_suffix(".zip.part")
    size = RELEASE["size"]
    for attempt in range(3):
        offset = part.stat().st_size if part.exists() else 0
        if offset >= size:
            if matches(part, RELEASE):
                part.replace(archive)
                return
            part.unlink()
            offset = 0
        request = Request(URL, headers={"Range": f"bytes={offset}-"} if offset else {})
        try:
            with urlopen(request, timeout=90) as response:
                if response.status == 200:
                    offset = 0
                elif (response.status != 206 or
                      response.headers.get("Content-Range") != f"bytes {offset}-{size-1}/{size}"):
                    raise ValueError("Unexpected Hugging Face download range")
                with part.open("ab" if offset else "wb") as output:
                    last = -1
                    while block := response.read(CHUNK):
                        offset += len(block)
                        if offset > size:
                            raise ValueError("Hugging Face ZIP exceeds the expected size")
                        output.write(block)
                        if offset * 10 // size > last:
                            last = offset * 10 // size
                            print(f"D10 download {offset * 100 // size}%", flush=True)
            if offset < size:
                raise EOFError("Incomplete Hugging Face download")
        except (OSError, HTTPException, EOFError) as exc:
            if attempt == 2:
                raise RuntimeError(f"Download failed. Retry or place the verified ZIP at {archive}") from exc
            time.sleep(2 ** attempt)
            continue
        if matches(part, RELEASE):
            part.replace(archive)
            return
        part.unlink()
        raise ValueError("Hugging Face ZIP failed SHA-256 verification. Retry the download.")


def upgrade_nodes(src, home):
    """Prepare legacy users from a separate verified source tree. Keep their originals."""
    name = "H3Depth_nodes_only.zip"
    cache = home / name
    spec = dict(size=628095, sha256="4a52964c4e960c3963add21efa7ac26e1a2783d00da0e6aad9d61a008213ad7e")
    if not cache.exists():
        print("Fetching updated H3Depth tools (614 KiB)...", flush=True)
        try:
            with urlopen(URL.replace(ARCHIVE, name), timeout=30) as stream:
                data = stream.read(spec["size"] + 1)
        except (OSError, HTTPException):
            print(f"Offline: keeping original features. Place {name} in {home} to upgrade.")
            return src
        if hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError("Unexpected H3Depth tools archive")
        with cache.open("xb") as out:
            out.write(data)
    if not matches(cache, spec):
        raise ValueError(f"Wrong H3Depth tools checksum: {cache}")
    root = home / "hf_nodes"
    with zipfile.ZipFile(cache) as package:
        for path, expected in RELEASE["files"].items():
            if path.startswith("custom_nodes/"):
                dest = root / path
                if dest.exists() and not matches(dest, expected):
                    raise ValueError(f"Modified H3Depth tools file: {dest}")
                if not dest.exists():
                    package.extract(path, root)
    return root / "custom_nodes/h3_depth_tools"


def target(name, home, models):
    if name.startswith("models/"):
        return models / name.removeprefix("models/")
    return home / name


def install(archive, home, models):
    # Never require a network connection to reuse a working previous installation.
    marker = "custom_nodes/h3_depth_tools/__init__.py"
    if matches(home / marker, LEGACY["files"][marker]) and all(
            matches(target(n, home, models), spec) for n, spec in LEGACY["files"].items()):
        print("Previous D10 source and weights verified. No download needed.")
        return
    release = LEGACY if archive.exists() and archive.stat().st_size == LEGACY["size"] else RELEASE
    missing = {}
    for name, expected in release["files"].items():
        dest = target(name, home, models)
        if dest.exists():
            if matches(dest, expected):
                continue
            # Complete a partial legacy installation using the new archive.
            old = LEGACY["files"].get(name)
            if release is LEGACY or old is None or not matches(dest, old):
                raise ValueError(f"Existing file differs from D10. Move it aside before retrying: {dest}")
        missing[name] = dest
    if not missing:
        print("D10 source and weights verified. No download needed.")
        return
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        print(f"Fetching {URL} to {archive}", flush=True)
        fetch(archive)
    elif not matches(archive, release):
        raise ValueError(f"Wrong D10 archive size or SHA-256. Move aside or replace {archive}")
    with zipfile.ZipFile(archive) as package:
        # Destinations come exclusively from the reviewed release manifest.
        for name, dest in missing.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            expected = release["files"][name]
            if package.getinfo(name).file_size != expected["size"]:
                raise ValueError(f"Wrong size for {name}")
            output = tempfile.NamedTemporaryFile(dir=dest.parent, delete=False)
            temp = Path(output.name)
            try:
                with output:
                    with package.open(name) as stream:
                        if digest(stream, output) != expected["sha256"]:
                            raise ValueError(f"Unexpected D10 file content: {name}")
                temp.replace(dest)
            finally:
                temp.unlink(missing_ok=True)
    print(f"Installed and verified {len(missing)} D10 files.")


if __name__ == "__main__":
    try:
        install(Path(sys.argv[1]), Path(os.environ["H3_HOME"]), Path(os.environ["H3_MODELS"]))
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
        sys.exit(f"D10 setup failed: {exc}")
