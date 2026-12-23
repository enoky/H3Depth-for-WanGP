# Sourced by setup.sh. Keep ComfyUI and its packages out of WanGP's interpreter.
H3_REV=0044fea85e9e7d1bfadddbcae4140d52c21fbdcc
export H3_HOME="${H3_HOME:-$WORKSPACE/H3Depth}"
export H3_MODELS="${H3_MODELS:-$H3_HOME/models}"
H3_ENV="$LOCAL_DIR/h3env"
if [ "$ENV_ON_VOLUME" = 1 ]; then H3_ENV="$H3_HOME/venv"; fi
export H3_PYTHON="$H3_ENV/bin/python"
export H3_OUTPUT="${H3_OUTPUT:-$WANGP_DIR/outputs/H3Depth}"

install_nodes() {
    local archive="${H3_ZIP:-$SCRIPT_DIR/H3Depth.zip}"
    if [ ! -f "$archive" ]; then
        [ -f "$H3_HOME/custom_nodes/h3_depth_tools/nodes_video.py" ] ||
            warn "Place H3Depth.zip next to setup.sh and rerun install to enable inference."
        return 0
    fi
    # Only extract the known source distribution. Never install arbitrary uploaded code.
    local digest=fd95763423d32f673c8fe4b72f4f8e0613a7b1549ee079ae326520999aea9e42
    [ "$(sha256sum "$archive" | cut -d' ' -f1)" = "$digest" ] ||
        die "Unexpected H3Depth.zip. See README for manual installation."
    "$VENV_DIR/bin/python" - "$archive" "$H3_HOME" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as archive:
    for item in archive.namelist():
        if item.startswith("custom_nodes/h3_depth_tools/"):
            archive.extract(item, sys.argv[2])
PY
}

install_h3() {
    local comfy="$H3_HOME/ComfyUI" stamp="$H3_ENV/.installed"
    mkdir -p "$H3_MODELS"/{diffusion_models,vae,loras,depth_heads,rowan_inpaint}
    install_nodes
    if [ ! -d "$comfy/.git" ]; then
        git init -q "$comfy"
        git -C "$comfy" remote add origin https://github.com/Comfy-Org/ComfyUI.git
    fi
    if [ "$(git -C "$comfy" rev-parse HEAD 2>/dev/null || true)" != "$H3_REV" ]; then
        git -C "$comfy" fetch --depth 1 origin "$H3_REV"
        git -C "$comfy" checkout --detach "$H3_REV"
    fi
    if [ -x "$H3_PYTHON" ] && [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$H3_REV-$STACK-v1" ]; then
        return 0
    fi
    log "Installing the isolated MiniMax H3 backend"
    uv venv --clear --python-preference only-managed --python 3.11 "$H3_ENV"
    uv pip install --python "$H3_PYTHON" --index-url "$TORCH_INDEX" torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0
    # No Comfy frontend, workflow templates or web service.
    grep -v '^comfyui-' "$comfy/requirements.txt" > "$H3_ENV/backend.txt"
    uv pip install --python "$H3_PYTHON" -r "$H3_ENV/backend.txt" 'transformers==4.57.6' 'torch==2.10.0' 'torchvision==0.25.0'
    "$H3_PYTHON" -I "$SCRIPT_DIR/plugins/h3depth/worker.py" --check
    echo "$H3_REV-$STACK-v1" > "$stamp"
    ENV_CHANGED=1
}
