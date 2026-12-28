"""Shared local setup for install_linux.sh and install_windows.bat."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

import install_d10
import prepare_rowan
from plugins.h3depth.settings import BASE

ROOT = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"
UPSTREAM = "https://github.com/deepbeepmeep/WanGP.git"


def ask_path(prompt, default=None, *, interpreter=False):
    value = input(prompt + (f" [{default}]" if default else "") + ": ").strip().strip('"')
    if not value and not default:
        raise ValueError("A path is required.")
    path = Path(value or default).expanduser()
    # Resolving bin/python symlinks loses the virtual environment on Linux.
    return path.absolute() if interpreter else path.resolve()


def require_tools(names, package):
    if all(shutil.which(name) for name in names):
        return
    if not WINDOWS:
        raise RuntimeError(f"Install {', '.join(names)} and rerun install_linux.sh.")
    print(f"Installing {package} with WinGet...", flush=True)
    subprocess.run(["winget", "install", "--exact", "--id", package, "--source", "winget"], check=True)
    # The parent process keeps its original PATH after a WinGet install.
    import winreg
    for hive, key in ((winreg.HKEY_CURRENT_USER, "Environment"),
                      (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
        with winreg.OpenKey(hive, key) as handle:
            try:
                path = winreg.QueryValueEx(handle, "Path")[0]
            except FileNotFoundError:
                continue
            os.environ["PATH"] += os.pathsep + os.path.expandvars(path)
    if not all(shutil.which(name) for name in names):
        raise RuntimeError(f"Add {', '.join(names)} to PATH and reopen setup.")


def fresh_install(root):
    # Upstream setup.py interpolates the environment path in shell commands.
    if not WINDOWS and any(ch in str(root) for ch in '"$`\\'):
        raise ValueError("Choose a WanGP path without shell expansion characters.")
    if WINDOWS and any(ch in str(root) for ch in '%!'):
        raise ValueError("Choose a WanGP path without % or ! for the Windows setup scripts.")
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError("Fresh setup requires a new or empty folder. Choose Yes to reuse WanGP.")
    require_tools(["git"], "Git.Git")
    root.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", UPSTREAM, str(root)], check=True)
    # Use the hardware profiles from WanGP’s install scripts with uv-managed Python.
    subprocess.run([sys.executable, "-X", "utf8", "setup.py", "install", "--env", "uv", "--auto"],
                   cwd=root, check=True)


def find_python(root):
    # Ask WanGP which environment is active. Older and portable builds may
    # lack the discovery API, so allow an explicit interpreter in that case.
    if (root / "installation/environments.py").is_file():
        code = ("from installation.environments import installation_environments as envs; "
                "print(envs('.')['python'] or '')")
        result = subprocess.run([sys.executable, "-X", "utf8", "-c", code], cwd=root,
                                stdout=subprocess.PIPE, encoding="utf-8")
        if not result.returncode and result.stdout.strip():
            path = Path(result.stdout.strip().splitlines()[-1])
            if path.is_file():
                return path
    return ask_path("Full path to the Python executable used by WanGP", interpreter=True)


def enable_plugin(root, config):
    enabled = config.setdefault("enabled_plugins", [])
    if not isinstance(enabled, list):
        raise ValueError("Expected enabled_plugins to be a list in wgp_config.json.")
    if "h3depth" in enabled:
        return
    enabled.append("h3depth")
    path = root / "wgp_config.json"
    if path.exists():
        backup = root / "wgp_config.before-h3depth.json"
        if not backup.exists():
            shutil.copy2(path, backup)
    with tempfile.NamedTemporaryFile("w", dir=root, encoding="utf-8", delete=False) as f:
        json.dump(config, f, indent=4)
    Path(f.name).replace(path)


def checkpoints(root, python, config):
    folders = [root / name.strip() for name in (config.get("checkpoints_paths") or ["ckpts", "."])
               if name.strip()]
    if not folders:
        raise ValueError("No checkpoint folders configured.")
    for names in BASE.values():
        path = next((folder / name for name in names for folder in folders if (folder / name).is_file()), None)
        if path is None:
            path = folders[0] / names[0]
            print(f"Downloading {names[0]} to {folders[0]}...", flush=True)
            subprocess.run([python, "-I", "-c",
                            "import sys; from huggingface_hub import hf_hub_download; "
                            "hf_hub_download('DeepBeepMeep/MiniMax-H3', sys.argv[1], local_dir=sys.argv[2])",
                            names[0], folders[0]], cwd=root, check=True)
        print(f"Checking {path}", flush=True)
        subprocess.run([python, "-I", "-c",
                        "import sys; from safetensors import safe_open\n"
                        "with safe_open(sys.argv[1], framework='pt') as f:\n"
                        "    if not f.keys(): raise ValueError('Empty checkpoint')", path], cwd=root, check=True)


def install(root, fresh):
    require_tools(["ffmpeg", "ffprobe"], "Gyan.FFmpeg")
    if fresh:
        fresh_install(root)
    if not (root / "wgp.py").is_file() or not (root / "models/minimax_h3/minimax_h3_main.py").is_file():
        raise ValueError("Select the WanGP folder containing wgp.py with MiniMax H3 support.")
    config_path = root / "wgp_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8-sig")) if config_path.exists() else {}
    executable = "env_uv/Scripts/python.exe" if WINDOWS else "env_uv/bin/python"
    python = root / executable if fresh else find_python(root)
    print(f"Using WanGP interpreter {python}", flush=True)
    subprocess.run([python, "-I", "-c",
                    "import sys, torch, gradio, huggingface_hub, safetensors; "
                    "print(torch.cuda.get_device_name() if torch.cuda.is_available() else "
                    "sys.exit('WanGP needs CUDA-enabled PyTorch and an NVIDIA driver.'))"],
                   cwd=root, check=True)
    if fresh and not WINDOWS:
        launcher = root / "Start_H3Depth.sh"
        launcher.write_text("""#!/usr/bin/env bash
set -e
cd -- "$(dirname -- "$0")"
source env_uv/bin/activate
while true; do
    env_uv/bin/python wgp.py "$@" && exit 0
    status=$?
    if [[ $status != 42 ]]; then exit "$status"; fi
done
""", encoding="utf-8")
        launcher.chmod(0o755)
    elif fresh:
        launcher = root / "Start_H3Depth.bat"
        launcher.write_text('@echo off\ncd /d "%~dp0"\ncall "env_uv\\Scripts\\activate.bat" || exit /b 1\n'
                            ':run\n"env_uv\\Scripts\\python.exe" wgp.py %*\n'
                            'if "%errorlevel%"=="42" goto run\npause\n', encoding="ascii")
    home = Path(os.environ.get("H3_HOME", root / "H3Depth"))
    models = Path(os.environ.get("H3_MODELS", home / "models"))
    if not home.is_absolute() or not models.is_absolute():
        raise ValueError("H3_HOME and H3_MODELS must be absolute paths.")
    install_d10.install(ROOT / install_d10.ARCHIVE, home, models)
    prepare_rowan.prepare(home / "custom_nodes/h3_depth_tools", home / "rowan_d10", upgrade=True)
    plugin = root / "plugins/h3depth"
    shutil.copytree(ROOT / "plugins/h3depth", plugin, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run([python, "-I", "-X", "utf8", plugin / "worker.py", "--check"], cwd=root, check=True)
    checkpoints(root, python, config)
    enable_plugin(root, config)
    if fresh:
        print(f"Ready. Start WanGP with {launcher}")
    else:
        print("Ready. Start WanGP with your usual launcher and open H3Depth.")


if __name__ == "__main__":
    fresh = sys.argv[1] == "new"
    try:
        print("Missing INT8 checkpoints and D10 files will be downloaded. Allow 35 GB or more for a new install.")
        root = (ask_path("New WanGP folder", Path.home() / "WanGP") if fresh else
                ask_path("Existing WanGP folder containing wgp.py"))
        install(root, fresh)
    except (OSError, RuntimeError, ValueError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        sys.exit(f"Local setup failed: {exc}")
