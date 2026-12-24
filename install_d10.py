"""Optional, checksum-pinned installer for Rowan's D10 release on RunPod."""
import hashlib
import json
import logging
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
import zipfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = "H3Depth_D10_ComfyUI.zip"
RELEASE = json.loads((ROOT / "d10_release.json").read_text())
URL = "https://gofile.io/d/dWSvnd8L"
REV = "04f264e079ba984b6071f05979514fff3c2524e3"
CLIENT_SHA256 = "e4064d5b6da15a06e30b9b9bdfecfe18981b72bd42795b80bb245417f1c13aac"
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
    """Run in a disposable uv environment, separate from WanGP."""
    import requests
    source = f"https://raw.githubusercontent.com/martadams89/gofile-dl/{REV}/run.py"
    response = requests.get(source, timeout=30)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != CLIENT_SHA256:
        raise ValueError("Unexpected GoFile client checksum")
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "run.py"
        script.write_bytes(response.content)
        client = runpy.run_path(str(script))["GoFile"]()
    # The upstream CLI logs guest tokens at INFO level.
    logging.getLogger("GoFile").disabled = True
    client.update_token()
    if not client.token:
        raise RuntimeError("GoFile guest access unavailable")
    listing = client.fetch_contents(client.parse_content_id(URL))
    item = (listing or {}).get("data", {})
    link = item.get("link", "")
    parsed = urlsplit(link)
    if (item.get("name") != ARCHIVE or item.get("size") != RELEASE["size"]
            or parsed.scheme != "https" or not (parsed.hostname or "").endswith(".gofile.io")):
        raise ValueError("GoFile did not return the expected D10 file. Check the release link.")
    incoming = archive.with_suffix(".zip.incoming")
    last = -1

    def progress(percent):
        nonlocal last
        if percent // 10 > last:
            last = percent // 10
            print(f"D10 download {percent}%", flush=True)

    # Upstream uses a sibling .part for Range requests and can return normally on failure.
    for attempt in range(2):
        client.download(link, str(incoming), chunk_size=CHUNK, progress_callback=progress,
                        retry_attempts=2, retry_delay=4)
        if not incoming.exists():
            raise RuntimeError("GoFile download failed. Retry or provide the verified ZIP locally.")
        if matches(incoming, RELEASE):
            incoming.replace(archive)
            return
        # A server ignoring Range can append a complete ZIP to a partial download.
        incoming.unlink()
        if attempt == 0:
            print("D10 download checksum mismatch. Retrying from the beginning.", flush=True)
    raise ValueError("GoFile archive failed SHA-256 verification")


def target(name, home, models):
    if name.startswith("models/"):
        return models / name.removeprefix("models/")
    return home / name


def install(archive, home, models):
    missing = {}
    for name, expected in RELEASE["files"].items():
        dest = target(name, home, models)
        if dest.exists():
            if not matches(dest, expected):
                raise ValueError(f"Existing file differs from D10. Move it aside before retrying: {dest}")
        else:
            missing[name] = dest
    if not missing:
        print("D10 source and weights verified. No download needed.")
        return
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        print(f"Fetching {URL} to {archive}", flush=True)
        subprocess.run(["uv", "run", "--isolated", "--no-project", "--python", sys.executable,
                        "--with", "requests==2.32.5", "--with", "pathvalidate==3.3.1",
                        "python", "-I", str(Path(__file__).resolve()), "--fetch", str(archive)], check=True)
    if not matches(archive, RELEASE):
        raise ValueError(f"Wrong D10 archive size or SHA-256. Move aside or replace {archive}")
    with zipfile.ZipFile(archive) as package:
        # Destinations come exclusively from the reviewed release manifest.
        for name, dest in missing.items():
            dest.parent.mkdir(parents=True, exist_ok=True)
            expected = RELEASE["files"][name]
            if package.getinfo(name).file_size != expected["size"]:
                raise ValueError(f"Wrong size for {name}")
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as output:
                temp = Path(output.name)
                try:
                    with package.open(name) as stream:
                        if digest(stream, output) != expected["sha256"]:
                            raise ValueError(f"Unexpected D10 file content: {name}")
                    output.close()
                    temp.replace(dest)
                finally:
                    temp.unlink(missing_ok=True)
    print(f"Installed and verified {len(missing)} D10 files.")


if __name__ == "__main__":
    try:
        if sys.argv[1:2] == ["--fetch"]:
            fetch(Path(sys.argv[2]))
        else:
            install(Path(sys.argv[1]), Path(os.environ["H3_HOME"]), Path(os.environ["H3_MODELS"]))
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        sys.exit(f"D10 setup failed: {exc}")
