# H3Depth for WanGP

**Original H3Depth work by [Rowan](https://ko-fi.com/rowan3d).**

Generate relative video depth with MiniMax H3 and the D10 LoRA in a WanGP tab. Near objects are bright and distant objects are dark. The scale is consistent within a clip and does not represent metres.

The plugin uses WanGP’s native MiniMax H3 transformer, video VAE, LoRA loader and GPU memory management. It opens the same checkpoint files in a cancellable worker using WanGP’s Python environment. It releases any resident WanGP model before loading the depth job. One inference run serves every export. No ComfyUI checkout, second Python environment or text encoder is needed.

**Experimental GPU support.** The native path has CPU tests with reduced models. The full D10 weights and a CUDA run are still needed to validate depth quality, memory use and window continuity.

## RunPod setup

1. Use a Linux NVIDIA pod with HTTP port 7860 and persistent storage at `/workspace`. The source workflow reports a 16 GB RTX 4080 with 64 GB system RAM. Allow space for the WanGP environment and archive, checkpoints, intermediate depth master and exports.
2. Put this checkout in its own directory, separate from `/workspace/WanGP`. Place the original **H3Depth.zip** beside `setup.sh` or point `H3_ZIP` to it. The installer verifies the supplied archive and extracts only the nodes and caption. The adapter targets the supplied D10 distribution. An existing extraction at `/workspace/H3Depth/custom_nodes/h3_depth_tools` can also be reused.
3. From this directory run `bash setup.sh install`. This adapts [enoky/WanGP-runpod](https://github.com/enoky/WanGP-runpod/blob/main/setup.sh), installs WanGP, copies the plugin and prepares a WanGP-compatible copy of Rowan's tools at `/workspace/H3Depth/rowan_d10`. Keep `prepare_rowan.py` beside the installer. Upgrading from the old version requires running install once. Existing ComfyUI files are left untouched.
4. Supply the weights below. Run `bash setup.sh start`, open the pod's HTTP URL and use the password printed in the log. On a fresh WanGP profile, enable **H3Depth** in **Apps & PlugIn Manager** and restart if the tab is absent. Setup enables the plugin on first copy when an existing default config is present and respects later changes.
5. Click **Check requirements** after selecting exports. Start with a few seconds at 512 px. Use the default 1280 px and 124 frames per window for higher detail. Lower the long side or window if VRAM runs out.

Running `bash setup.sh` combines install and start. After pod restarts use `bash setup.sh start`. To update, pull this repository first, then run `bash setup.sh update`. Keep the checkout, including `install_h3.sh` and `plugins/`, together. Authentication is on by default. Only allow trusted users to submit media.

## Model files

### WanGP checkpoints

Install **MiniMax H3 Ref2VA Pruned 20B** in WanGP. The plugin searches the configured WanGP checkpoint folders (normally `WanGP/ckpts`) using the host's file locator. **Check requirements** shows the files selected. No files are duplicated or downloaded by the depth worker.

| Component | Accepted WanGP filenames |
| --- | --- |
| Transformer, first match wins | `MiniMax-H3-Ref2VA-pruned_rank8_int8_convrot.safetensors` or `MiniMax-H3-Ref2VA-pruned_rank8_bf16.safetensors` |
| Full 36-block video VAE | `MiniMax-H3-video_vae_fp16.safetensors` |

WanGP may install a quantized VAE by default. If needed, obtain the full FP16 video VAE from [WanGP's MiniMax H3 weights](https://huggingface.co/DeepBeepMeep/MiniMax-H3). D10 merges learned updates into the decoder's floating-point projections. Quantized, Light and Sol VAEs, FL2VA, distilled checkpoints and renamed ComfyUI files are unsupported.

### Rowan D10 files

Paths are relative to `/workspace/H3Depth/models`. The supplied ZIP includes the cached caption but no weights.

| File | Source or use |
| --- | --- |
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

Override `H3_HOME`, `H3_MODELS` or `H3_OUTPUT` with absolute paths before both install and start. `H3_MODELS` controls the Rowan files only. WanGP settings such as `WANGP_DIR`, `WANGP_PORT`, `WANGP_REF` and `WANGP_STACK` remain available. Use the default output location unless an alternate path is permitted by your Gradio installation.

## Verification

From the checkout, run `bash tests/install.sh` for installation and config checks. The ZIP extraction test runs when the archive is present. With default RunPod paths, run the remaining tests separately.

```bash
PYTHONPATH=/workspace/WanGP /opt/wangp/venv/bin/python -m unittest tests.test_plugin tests.test_native tests.test_exports
```

The native tests use WanGP's transformer and decoder with small random weights and substitute CPU-safe memory planning. The CPU export test uses a generated test clip and synthetic depth. It checks frame counts, audio, 16-bit encoding, stereo and RGBD. To verify inference on a provisioned GPU, process a clip longer than one window, check continuity at the joins, and test the optional 2× and inpainting weights separately.
