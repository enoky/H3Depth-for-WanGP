#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PATH="$HOME/.local/bin:$PATH"

echo "Close WanGP before setup. Review LICENSE_MiniMax-H3.txt before downloading models."
while true; do
    read -r -p "Do you already have WanGP installed? [y/n] " answer
    case "${answer,,}" in
        y|yes) mode=existing; break ;;
        n|no) mode=new; break ;;
        *) echo "Please enter y or n." ;;
    esac
done

# Only the system package manager needs elevated privileges.
missing=()
if ! command -v ffmpeg >/dev/null || ! command -v ffprobe >/dev/null; then missing+=(ffmpeg); fi
if ! command -v uv >/dev/null && ! command -v curl >/dev/null; then missing+=(curl); fi
if [[ $mode == new ]]; then
    command -v git >/dev/null || missing+=(git)
    if command -v apt-get >/dev/null && command -v dpkg-query >/dev/null; then
        for pkg in build-essential libgl1 libportaudio2; do
            if ! dpkg-query -W -f='${Status}' "$pkg" 2>/dev/null | grep -q 'ok installed'; then
                missing+=("$pkg")
            fi
        done
    fi
fi
if (( ${#missing[@]} )); then
    echo "Missing packages: ${missing[*]}"
    if command -v apt-get >/dev/null; then
        manager=(apt-get install)
    elif command -v dnf >/dev/null; then
        manager=(dnf install)
    elif command -v pacman >/dev/null; then
        manager=(pacman -S --needed)
    else
        echo "Install these packages with your distribution's package manager, then retry." >&2
        exit 1
    fi
    elevate=()
    if (( EUID != 0 )); then elevate=(sudo); fi
    if [[ ${manager[0]} == apt-get ]]; then "${elevate[@]}" apt-get update; fi
    "${elevate[@]}" "${manager[@]}" "${missing[@]}"
fi

encoders=$(ffmpeg -hide_banner -encoders)
if [[ $encoders != *libx264* ]]; then
    echo "Install an FFmpeg build with libx264 support for H3Depth MP4 exports." >&2
    exit 1
fi
if ! command -v uv >/dev/null; then
    echo "Installing uv in $HOME/.local/bin..."
    script=$(mktemp)
    trap 'rm -f -- "$script"' EXIT
    curl -fsSL --proto '=https' --proto-redir '=https' https://astral.sh/uv/install.sh -o "$script"
    UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh "$script"
fi
uv run --no-config --no-project --isolated --python '>=3.11,<3.13' python -X utf8 install_local.py "$mode"
