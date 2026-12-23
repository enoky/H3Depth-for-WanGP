#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export WORKSPACE
WORKSPACE=$(mktemp -d)
trap 'rm -rf "$WORKSPACE"' EXIT
export WANGP_DIR="$WORKSPACE/WanGP" WANGP_LOCAL_DIR="$WORKSPACE/local"
unset H3_HOME H3_MODELS H3_OUTPUT
source ./setup.sh help >/dev/null
mkdir -p "$WANGP_DIR/plugins" "$VENV_DIR/bin"
ln -s "$(command -v python3)" "$VENV_DIR/bin/python"
echo '{"other":42,"enabled_plugins":["existing"]}' > "$WANGP_DIR/wgp_config.json"
install_plugins
install_plugins
cmp plugins/h3depth/plugin.py "$WANGP_DIR/plugins/h3depth/plugin.py"
python3 - "$WANGP_DIR/wgp_config.json" <<'PY'
import json, sys
with open(sys.argv[1]) as file:
    assert json.load(file) == {"other": 42, "enabled_plugins": ["existing", "h3depth"]}
PY
echo '{"enabled_plugins":[]}' > "$WANGP_DIR/wgp_config.json"
install_plugins
grep -Fxq '{"enabled_plugins":[]}' "$WANGP_DIR/wgp_config.json"
if [ -f "${H3_ZIP:-H3Depth.zip}" ]; then
    install_nodes
    "$VENV_DIR/bin/python" prepare_rowan.py "$H3_HOME"
    test -s "$H3_HOME/rowan_d10/long_video.py"
    test -s "$H3_HOME/custom_nodes/h3_depth_tools/cond_cache/h3_cond_02e8e740796e7871.pt"
fi
