# Sourced by setup.sh. H3 runs in WanGP’s own environment.
export H3_HOME="${H3_HOME:-$WORKSPACE/H3Depth}"
export H3_MODELS="${H3_MODELS:-$H3_HOME/models}"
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
    mkdir -p "$H3_MODELS"/{loras,depth_heads,rowan_inpaint}
    if [ "${DOWNLOAD_H3DEPTH:-0}" = 1 ]; then
        log "Checking Rowan D10 files for WanGP"
        "$VENV_DIR/bin/python" -I "$SCRIPT_DIR/install_d10.py" \
            "${H3_D10_ZIP:-$WORKSPACE/downloads/H3Depth_D10_ComfyUI.zip}"
    else
        install_nodes
    fi
    if [ -f "$H3_HOME/custom_nodes/h3_depth_tools/nodes_video.py" ]; then
        log "Preparing Rowan D10 for native WanGP"
        "$VENV_DIR/bin/python" "$SCRIPT_DIR/prepare_rowan.py" "$H3_HOME" --upgrade
        "$VENV_DIR/bin/python" -I "$WANGP_DIR/plugins/h3depth/worker.py" --check
    fi
}
