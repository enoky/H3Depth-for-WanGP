# H3Depth for WanGP

**Original H3Depth work by [Rowan](https://ko-fi.com/rowan3d).**

Generate relative video depth with MiniMax H3 and the D10 LoRA in a WanGP tab. Near objects are bright and distant objects are dark. The scale is consistent within a clip and does not represent metres.

The plugin runs the original H3Depth long-video inference code in a separate Python process. It uses ComfyUI as a library, with no ComfyUI server, extra port or workflow editor. Each job acquires WanGP's GPU lock, releases the resident WanGP model, loads H3 once and shares the resulting depth across all requested exports. Cancellation terminates the worker and its FFmpeg processes.

## RunPod setup

1. Use a Linux NVIDIA pod with HTTP port 7860 and persistent storage at `/workspace`. The source workflow reports a 16 GB RTX 4080 with 64 GB system RAM. Allow room for two Python environments, their archive, about 28 GB of models, the intermediate master and exports. The isolated backend adds a second PyTorch installation.
2. Put this checkout in its own directory, separate from `/workspace/WanGP`. Place the original **H3Depth.zip** beside `setup.sh` or point `H3_ZIP` to it. The installer verifies the supplied archive and extracts only the nodes and caption. For a different trusted distribution, manually place its `custom_nodes/h3_depth_tools` under `/workspace/H3Depth` and omit the ZIP.
3. From this directory run `bash setup.sh install`. This adapts [enoky/WanGP-runpod](https://github.com/enoky/WanGP-runpod/blob/main/setup.sh), installs WanGP, copies the plugin and prepares the pinned ComfyUI backend. Only use a dedicated H3Depth directory since setup manages its ComfyUI checkout.
4. Supply the weights below. Run `bash setup.sh start`, open the pod's HTTP URL and use the password printed in the log. On a fresh WanGP profile, enable **H3Depth** in **Apps & PlugIn Manager** and restart if the tab is absent. Setup enables the plugin on first copy when an existing default config is present and respects later changes.
5. Click **Check requirements** after selecting exports. Start with a few seconds at 512 px. Use the default 1280 px and 124 frames per window for higher detail. Lower the long side or window if VRAM runs out.

Running `bash setup.sh` combines install and start. After pod restarts use `bash setup.sh start`. To update, pull this repository first, then run `bash setup.sh update`. Keep the checkout, including `install_h3.sh` and `plugins/`, together. Authentication is on by default. Only allow trusted users to submit media.

## Model files

Paths are relative to `/workspace/H3Depth/models`. The supplied source ZIP includes the caption cache, **no weights**. No text encoder is needed.

| File | Source or use |
| --- | --- |
| `diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` | [MiniMax H3 base](https://huggingface.co/Comfy-Org/MiniMax-H3) |
| `vae/minimax_h3_video_vae_fp16.safetensors` | Same base repository |
| `loras/minimax_h3_depth_d10_step40000.safetensors` | Required from the original D10 release |
| `depth_heads/h3_depth_head_c_d10.safetensors` | Required from the original D10 release |
| `depth_heads/h3_depth_head_2x_d10.safetensors` | Optional 2× pass |
| `rowan_inpaint/Rowan_High-Depth_Inpaint_v1-Medium.pth` | Optional Rowan stereo inpainting |

Obtain the D10 files from the model provider. Use only trusted weights. The original Rowan loader uses Python pickle.

## License and credits

The [MIT license](LICENSE) covers the WanGP integration. MiniMax H3 and the D10 model weights have separate terms. Review the [MiniMax H3 Community License Agreement](LICENSE_MiniMax-H3.txt), including its territorial and commercial restrictions, before use. Keep the agreement and [NOTICE](NOTICE) with any permitted redistribution of MiniMax H3 works.

See the [D10 training data and dataset licenses](TRAINING_DATA.md) and [individual Objaverse model credits](ATTRIBUTION_objaverse_d10.md). The original H3Depth distribution and model weights are supplied separately from this repository.

## Processing and outputs

Upload a video, set start and end in seconds or timecode, and choose 24 fps (training rate) or source rate. Auto motion packing uses more samples on rapid movement. Context and handover are limited internally to fit the window. The optional 2× head uses a second pass and benefits from high-resolution sources.

The defaults produce a lossless gray16 FFV1 MKV and a side-by-side RGB/depth MP4 with audio when available. Other exports include an 8-bit preview, ZIP of 16-bit PNGs, cross-eyed or parallel stereo, and Rowan3D RGBD with a JSON sidecar. Inversion applies to depth exports only. Keep the sidecar with its video. Each successful job gets a unique folder under `WanGP/outputs/H3Depth`. Remove old exports when no longer needed.

Override `H3_HOME`, `H3_MODELS` or `H3_OUTPUT` with absolute paths before both install and start. To reuse an existing model tree, point `H3_MODELS` at its models directory. WanGP settings such as `WANGP_DIR`, `WANGP_PORT`, `WANGP_REF` and `WANGP_STACK` remain available. Use the default output location unless an alternate path is permitted by your Gradio installation.

## Verification

From the checkout, run `bash tests/install.sh` for installation and config checks. The ZIP extraction test runs when the archive is present. With default RunPod paths, run the remaining tests separately.

```bash
PYTHONPATH=/workspace/WanGP /opt/wangp/venv/bin/python -m unittest tests.test_plugin
/opt/wangp/h3env/bin/python -m unittest tests.test_exports
```

The CPU export test uses a generated test clip and synthetic depth. It checks frame counts, audio, 16-bit encoding, stereo and RGBD. To verify inference on a provisioned GPU, process a clip longer than one window, check continuity at the joins, and test the optional 2× and inpainting weights separately.
