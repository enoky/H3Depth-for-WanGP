# H3Depth for WanGP

**Original H3Depth work by [Rowan](https://ko-fi.com/rowan3d).**

If H3Depth has helped you with a project, please consider [buying Rowan a coffee on Ko-fi](https://ko-fi.com/rowan3d) as a thank-you for sharing this work with the community.

Generate relative video depth with MiniMax H3 and the D10 LoRA in a WanGP tab. Near objects are bright and distant objects are dark. The scale is consistent within a clip and does not represent metres.

The plugin uses WanGP’s native MiniMax H3 transformer, video VAE, LoRA loader and GPU memory management. It opens the same checkpoint files in a cancellable worker using WanGP’s Python environment. It releases any resident WanGP model before loading the depth job. One inference run serves every export. No ComfyUI checkout, second Python environment or text encoder is needed.

**Experimental GPU support.** The native path has CPU tests with reduced models. The D10 archive has been verified and its heads loaded on CPU. A full CUDA run is still needed to validate depth quality, memory use and window continuity.

## Windows setup

Use 64-bit Windows 10 or 11 with a CUDA-capable NVIDIA GPU, a current NVIDIA driver and [WinGet](https://learn.microsoft.com/windows/package-manager/winget/). Allow at least 35 GB of free space for a fresh installation, plus space for caches, temporary files and exports. Review the [MiniMax H3 license](LICENSE_MiniMax-H3.txt) before downloading the weights.

1. Download and extract this entire repository to a short, writable path such as `C:\H3Depth-Setup`. Keep it separate from WanGP. Close WanGP before installing.
2. Double-click **`install_windows.bat`**. Answer **Y** if WanGP already exists or **N** to install it.
   - **Y** — Enter the WanGP folder containing `wgp.py`. Setup asks WanGP for its active environment. If it cannot detect one, enter the full path to the Python interpreter used to launch WanGP, for example `D:\WanGP\env_venv\Scripts\python.exe`. Existing installations need MiniMax H3 support. Setup leaves WanGP and its Python packages in place.
   - **N** — Choose an empty or new directory such as `C:\WanGP`. Setup clones the official WanGP repository and uses the same hardware profiles as its Windows installer via `setup.py install --env uv --auto`. The environment goes in `env_uv`.
3. Wait for **Ready**. For a new installation, double-click **`Start_H3Depth.bat`** inside WanGP. For an existing installation, use your usual launcher. Open **H3Depth** and click **Check requirements**.

Setup uses WinGet for missing uv, FFmpeg and Git (Git is only needed for fresh installs). uv provides the setup interpreter. Setup verifies Rowan's D10 release, prepares the tools in `WanGP\H3Depth`, and installs the plugin in `WanGP\plugins\h3depth`. It checks the checkpoint folders in `wgp_config.json` and downloads only missing Ref2VA and video VAE models from [DeepBeepMeep/MiniMax-H3](https://huggingface.co/DeepBeepMeep/MiniMax-H3). It backs up an existing config to `wgp_config.before-h3depth.json` before first enabling the plugin.

For a manual download, put the verified [H3Depth_D10_ComfyUI.zip](https://huggingface.co/Rowan3D/H3Depth/resolve/ffc24e9b20036396cc68360fe389590af68ef077/H3Depth_D10_ComfyUI.zip) beside `install_windows.bat`. After WanGP's environment is installed, choose **Y** to retry the plugin setup or to upgrade the plugin. Keep the setup folder to reuse the downloaded archive. For batch processing, enter local paths such as `D:\Videos` and `D:\Results`.

## Local Linux setup

Use x86-64 Linux with Bash, a CUDA-capable NVIDIA GPU and a current driver. Allow at least 35 GB for a fresh installation plus space for caches and exports. Review the [MiniMax H3 license](LICENSE_MiniMax-H3.txt) before downloading the weights.

Close WanGP and extract this repository into a separate writable folder. Open a terminal in that folder and run as your normal user.

```bash
bash install_linux.sh
```

- **Yes** — Enter the existing WanGP directory containing `wgp.py`. Setup detects the active environment or asks for its Python path, for example `~/WanGP/venv/bin/python`. It keeps existing packages and compatible checkpoints. WanGP must already support MiniMax H3.
- **No** — Choose a new or empty directory. The default is `~/WanGP`. Setup clones WanGP and runs its hardware-specific installer with `setup.py install --env uv --auto`. It creates the environment in `env_uv` and an executable `Start_H3Depth.sh` in the WanGP folder.

Setup checks for FFmpeg with libx264, FFprobe and Git for fresh installations. It uses APT, DNF or pacman for missing system tools and may ask for sudo. On other distributions install the missing packages manually. If uv is missing, setup installs it under `~/.local/bin` using Astral's installer.

Both paths verify Rowan's D10 files in `WanGP/H3Depth`, download missing H3 checkpoints into the configured checkpoint directory and enable the plugin. Setup saves an existing config as `wgp_config.before-h3depth.json` before first enabling H3Depth. For a manual download, put the verified [H3Depth_D10_ComfyUI.zip](https://huggingface.co/Rowan3D/H3Depth/resolve/ffc24e9b20036396cc68360fe389590af68ef077/H3Depth_D10_ComfyUI.zip) beside `install_linux.sh`. Once the WanGP environment exists, choose **Yes** to retry or upgrade.

After **Ready**, start an existing installation as usual. For a new installation at the default location, run the following command, then open **H3Depth** and click **Check requirements**.

```bash
~/WanGP/Start_H3Depth.sh
```

## RunPod setup

Use a Linux NVIDIA pod with persistent storage at `/workspace` and HTTP port 7860. The original workflow reports a 16 GB RTX 4080 and 64 GB system RAM. Reserve at least 3 GB for the D10 archive and extracted files in addition to WanGP, its checkpoints and your exports.

From this checkout, review the [MiniMax H3 terms](LICENSE_MiniMax-H3.txt) and run the following to install WanGP and Rowan’s D10 tools and weights, then launch.

```bash
bash setup.sh install --download-h3depth
bash setup.sh start
```

For installation and launch in one command use `bash setup.sh --download-h3depth`. After pod restarts, use `bash setup.sh start`. Use the password printed in the log. If necessary, enable **H3Depth** in **Apps & PlugIn Manager** and restart WanGP.

### What the optional download installs

- Windows, Linux and RunPod download the full D10 ZIP (1.43 GB) directly from [Rowan’s official Hugging Face repository](https://huggingface.co/Rowan3D/H3Depth). The installer resumes interrupted downloads and checks the archive and extracted files against the SHA-256 hashes in [d10_release.json](d10_release.json).
- It keeps the archive in `/workspace/downloads/H3Depth_D10_ComfyUI.zip`. For a manual download, put the same verified release there or set `H3_D10_ZIP` to its absolute path and rerun the install command. A new release needs updated checksums.
- It installs the original source, cached caption, four model files and notices. Valid installed files are reused even if the archive has been removed. Verified older ZIPs and complete older installations still work offline. When repairing a partial install, setup can replace known older files. It stops if it finds local edits.
- It prepares the WanGP adapter under `/workspace/H3Depth/rowan_d10`. No ComfyUI installation is required. **WanGP’s base transformer and video VAE are separate** and must be present in WanGP’s checkpoint folders.

### Manual installation

Without the download flag, `bash setup.sh install` accepts the smaller original `H3Depth.zip` beside `setup.sh` or at `H3_ZIP`. That archive contains the tools and caption only. Supply the four model files separately as needed. An existing source extraction at `/workspace/H3Depth/custom_nodes/h3_depth_tools` can also be reused.

This installer adapts [enoky/WanGP-runpod](https://github.com/enoky/WanGP-runpod/blob/main/setup.sh). Keep this checkout separate from `/workspace/WanGP`. After pulling changes, run `bash setup.sh update`. To upgrade an older installation, run install once. Existing ComfyUI files are left untouched.

In the tab click **Check requirements** after selecting exports. Start with a few seconds at 512 px. Use 1280 px and 124 frames per window for higher detail. Lower either setting if VRAM runs out.

## Model files

### WanGP checkpoints

Install **MiniMax H3 Ref2VA Pruned 20B** in WanGP. The plugin searches the configured WanGP checkpoint folders (normally `WanGP/ckpts`) using the host's file locator. **Check requirements** shows the files selected. No files are duplicated or downloaded by the depth worker.

| Component | Accepted WanGP filenames |
| --- | --- |
| Transformer, first match wins | `MiniMax-H3-Ref2VA-pruned_rank8_int8_convrot.safetensors` or `MiniMax-H3-Ref2VA-pruned_rank8_bf16.safetensors` |
| Default video VAE | `minimax_h3/minimax_h3_video_vae_qkv_split_int8_convrot.safetensors` |
| Fallback video VAE | `MiniMax-H3-video_vae_fp16.safetensors` |

The plugin prefers WanGP's default INT8 ConvRot VAE. It checks the `minimax_h3` subfolder first, then the checkpoint root, then the FP16 fallback. If you already have the default VAE, no additional VAE download is needed. See [WanGP’s MiniMax H3 weights](https://huggingface.co/DeepBeepMeep/MiniMax-H3) for missing files.

D10 updates only the last four blocks of the full 36-block decoder and the output projection. The plugin converts the affected INT8 projections to floating point in memory, restores their original input basis and maps Rowan’s attention updates to WanGP’s separate query, key and value projections. Earlier blocks stay quantized. The checkpoint on disk is unchanged. Light and Sol VAEs, FL2VA, distilled checkpoints and renamed ComfyUI files are unsupported.

The H3 decoder uses tiles up to 256 px wide and tall with at least 64 px of overlap. Larger decoder tiles can leave a visible grid along depth edges. You can keep the processing resolution at 1280 px. Regenerate affected clips after updating the plugin.

### Rowan D10 files

Paths are relative to `/workspace/H3Depth/models`. The full Hugging Face release includes the first four files. Auto 3D downloads two additional models on first use.

| File | Source or use |
| --- | --- |
| `loras/minimax_h3_depth_d10_step40000.safetensors` | Required from the original D10 release |
| `depth_heads/h3_depth_head_c_d10.safetensors` | Required from the original D10 release |
| `depth_heads/h3_depth_head_2x_d10.safetensors` | Optional 2× pass |
| `rowan_inpaint/Rowan_High-Depth_Inpaint_v1-Medium.pth` | Optional Rowan stereo inpainting |
| `h3_auto3d/clip_vitb32_laion400m_visual_fp16.pth` | Optional Auto 3D shot rating from [OpenCLIP](https://github.com/mlfoundations/open_clip/releases/tag/v0.2-weights) |
| `h3_auto3d/iw3_sod_v1.pth` | Optional Auto 3D subject detection from [nunif/iw3](https://github.com/nagadomi/nunif/releases/tag/0.0.0) |

Use only trusted weights. The adapter uses PyTorch’s restricted weights-only loader for Rowan inpainting.

## License and credits

The [MIT license](LICENSE) covers the WanGP integration. MiniMax H3 and the D10 model weights have separate terms. Review the [MiniMax H3 Community License Agreement](LICENSE_MiniMax-H3.txt), including its territorial and commercial restrictions, before use. Keep the agreement and [NOTICE](NOTICE) with any permitted redistribution of MiniMax H3 works.

See the [D10 training data and dataset licenses](TRAINING_DATA.md) and [individual Objaverse model credits](ATTRIBUTION_objaverse_d10.md). The original H3Depth distribution and model weights are supplied separately from this repository. Rowan’s [Hugging Face node code](https://huggingface.co/Rowan3D/H3Depth/blob/ffc24e9b20036396cc68360fe389590af68ef077/custom_nodes/h3_depth_tools/LICENSE) carries its own GPLv3 license. Setup keeps a copy alongside the adapted nodes.

## Rowan feature support in v1.4

The plugin uses the [official D10 tools](https://huggingface.co/Rowan3D/H3Depth/tree/ffc24e9b20036396cc68360fe389590af68ef077/custom_nodes/h3_depth_tools). After updating the plugin, [refresh the adapter](#upgrading-to-v14) before using the new controls.

| Feature | WanGP behavior |
| --- | --- |
| Automatic strength | Rates shots with OpenCLIP. Set minimum, typical **Strength** and maximum for wide, medium and close shots. |
| Automatic convergence | Tracks the subject. A convergence of 0.5 puts the subject at screen depth. Edge protection can keep objects touching the sides behind the screen. |
| Adaptation | **follow** smooths within each shot. **per shot** targets a steady value for each shot. **never jumps** smooths across cuts. Increase stability to reduce variation. |
| Stereo rendering | Choose foreground growth or shrinkage, edge correction, smoothing, inpaint size and compression quality. Both eyes use one crop based on the largest possible shift across all frames. |
| Diagnostics | Burn strength, convergence and focus into stereo and comparison videos. Enable motion and window overlays separately. Leave these off for clean exports. |
| Swap eyes | Upload a finished side-by-side video. The separate button re-encodes the swapped view as MP4, copies compatible audio and keeps the original. No H3 inference is needed. |
| Exact dimensions | Set both width and height in multiples of 32 to override the processing long side. This can stretch the image. Leave both at zero to preserve aspect ratio. |
| Fast depth head | Rowan’s channels-last BF16 path runs by default on supported CUDA devices. Disable it for the standard head. |
| INT8 decoding | **Auto** prefers WanGP’s prequantized INT8 ConvRot VAE and falls back to the installed FP16 VAE. Explicit selections require that checkpoint. WanGP uses its own kernels and does not convert FP16 weights through Comfy Kitchen. |

**Auto 3D is opt-in.** Select a stereo export or a comparison, then enable either automatic control. First use downloads about 610 MB from the upstream releases linked above, checks both SHA-256 hashes and saves the visual part of OpenCLIP in FP16. Allow about 1 GB of temporary disk space. To run offline, copy the two prepared files into `H3_MODELS/h3_auto3d`. Each clip is analyzed once for all selected stereo exports. Comparison overlays show the selected values. RGBD keeps the manual settings. Depth-only jobs skip Auto 3D entirely.

WanGP retains its own upload, batch, cancellation, progress and memory controls. ComfyUI graph nodes, its browser and server routes, the hardware statistics panel and Windows Owl3D Shift app automation are outside this integration.

## Processing and outputs

Upload a video and set start and end in seconds or timecode. The default **Source · frame exact** mode keeps the source frames. **24 fps · resample** converts the video to the training rate and can duplicate or drop frames. Auto motion packing uses more samples on rapid movement. Context and handover are limited internally to fit the window. The optional 2× head uses a second pass and benefits from high-resolution sources.

Stereo exports automatically crop the replicated side borders after warping or inpainting. Both eyes use the same centered crop for the entire clip, based on strength and convergence. The plugin trims the top and bottom proportionally and restores the requested output size. Higher strength or convergence farther from 0.5 tightens the framing. RGBD, comparison and depth files keep their original framing.

The defaults produce a silent, lossless gray16 FFV1 MKV and a side-by-side RGB/depth MP4 with audio when available. Other exports include an 8-bit preview, ZIP of 16-bit PNGs, parallel (default) or cross-eyed stereo, and Rowan3D RGBD with a JSON sidecar. Inversion applies to depth exports only. Keep the sidecar with its video. The Hugging Face release omits the original RGBD writer, so WanGP writes the rgbd-v2 layout with a fixed parallax range for the clip. Each single upload gets a unique folder under `WanGP/outputs/H3Depth`. Remove old exports when no longer needed.

Override `H3_HOME`, `H3_MODELS` or `H3_OUTPUT` with absolute paths before both install and start. `H3_MODELS` controls the Rowan files only. WanGP settings such as `WANGP_DIR`, `WANGP_PORT`, `WANGP_REF` and `WANGP_STACK` remain available. Use the default output location unless an alternate path is permitted by your Gradio installation.

### Render new SBS versions from saved depth

Enable **Render SBS from saved depth** to adjust the stereo effect without running H3 again. Use the original color video and its lossless 16-bit FFV1 depth MKV with near objects bright. Inverted depth, previews and comparison videos are unsuitable.

- **Single clip** — Upload the source and its **Saved depth master**.
- **Folder batch** — Enable **Batch process a folder**. Set **Input folder** to the original clips, **Saved depth folder** to the folder containing the MKVs, and **Output folder** to the destination for the new renders. For example, `shot.mp4` pairs with `shot_depth.mkv`. Leave the depth folder blank to use `<output>/depth`. Use unique clip names and select numbered masters individually.

Match the start, end and frame rate used to generate the depth. The plugin checks frame counts and timestamps before rendering. It cannot detect inverted depth or a different shot with identical timing.

Choose **Stereo · stretch fill**, **Stereo · Rowan inpaint**, or both. Adjust strength, convergence, eye layout and other stereo controls, then click **Render SBS**. Stretch fill needs no H3 checkpoints. Inpainting needs its own weights and Auto 3D can download analysis models on first use.

The master stays untouched. Batch renders go into `stereo/` and `inpaint/`. Changing the settings or master creates a new version even when skipping verified outputs is enabled. Existing exports get to keep their names and new files receive a number when needed.

### Frame timing and verification

For shot-by-shot stereo work, keep **Source · frame exact** and leave **Audio for depth MKV and preview** off. AAC padding can lengthen each container and accumulate at cuts. Audio for comparisons, stereo and RGBD is controlled separately and defaults to on. Each shot stays separate.

The reader disables implicit frame duplication and dropping. Source mode checks the decoded frames in the selected time range and restores variable presentation timing on video exports as needed, relative to the first selected frame. A PNG sequence has frame numbers only. In 24 fps mode the expected count comes from the resampled reader.

After each clip, H3Depth decodes the source and finished videos to check frame counts and presentation timestamps. This adds processing time. Open `sync/<name>_sync.json` for source and export counts, reported frame rates, video and container durations, and maximum timestamp error. The source container duration covers the whole input file even when trimming. A count mismatch or a timestamp difference over 1 ms fails verification. H3Depth saves the failure report, withholds the unverified exports and continues the batch. Verification checks timing, not the visual content of the depth maps.

Matroska stores timestamps to millisecond precision. Even silent clips can accumulate small duration rounding errors if your editor places clips by container duration. For constant-rate footage, align clips by frame count at the original rational frame rate. Use the source timing for variable-rate footage.

### Upgrading to v1.4

Older installations can reuse all four D10 weights. If the original tools lack Auto 3D, setup fetches the verified [nodes-only ZIP](https://huggingface.co/Rowan3D/H3Depth/resolve/ffc24e9b20036396cc68360fe389590af68ef077/H3Depth_nodes_only.zip) (614 KiB) into the H3Depth folder. You can also place it there manually under its original filename. The older source stays intact. Offline installations without the ZIP retain the older feature set.

After updating this checkout, rerun the local installer and choose **Yes**. On RunPod, stop WanGP and run these commands from the updated H3Depth-for-WanGP directory.

```bash
python3 prepare_rowan.py "${H3_HOME:-/workspace/H3Depth}" --upgrade
bash setup.sh start
```

### Memory settings

**Transformer memory profile** defaults to WanGP’s current video profile, including a forced launch profile. Pick a profile from 0 through 5 (including 3+ and 4+) to override it for this run. H3Depth leaves WanGP’s saved settings unchanged. It uses Profile 5 if the host supplies no usable profile. The worker follows WanGP’s video preload settings and allocator selection when available. Dynamic preload requires MMGP’s optimized VRAM allocator. The VAE still uses separate tiling and offloading.

### Batch processing

1. Enable **Batch process a folder** in the H3Depth tab.
2. Enter absolute paths on the WanGP server, for example `/workspace/videos` and `/workspace/results`. H3Depth creates the output directory if needed. Only give trusted users access to the tab because it can read and write server files.
3. Choose the exports and click **Generate depth**. The same time range and settings apply to each video. Leave Start at `0` and End at `end` for full clips.

H3Depth takes a snapshot of supported video files directly inside the input folder and processes them in filename order. It skips subfolders and symbolic links. Check **Job status** for progress and failed filenames. A failed clip does not stop the batch. **Cancel** stops the current worker and the remaining queue. Completed files stay on disk. Retrieve batch outputs from the selected server directory.

**Background batches (v1.5).** Once Job status shows the batch has started, you can close the browser or disconnect from Gradio. Keep WanGP, its launch terminal and the pod running. Refreshing the page while a batch runs restores folder mode, paths, export choices, rendering settings and progress. The interface checks progress every two seconds until the batch finishes. **Reconnect to batch** reloads the settings and status manually, including the most recent result. Changes you make in the form do not affect a running batch. **Cancel** works after reconnecting. Only one H3Depth job can run at a time. These controls use the WanGP login when available. On an unauthenticated server all visitors share batch controls. Use a private instance. Single uploads still depend on their original connection.

**Resume after a restart.** After a server restart or cancellation, enter the same folders and settings and click **Generate depth** with **Skip verified clips on resume** enabled (the default). This starts a new batch. H3Depth checks the source path and SHA-256, processing choices, rendering version and model file metadata. It reuses a clip only when its verified sync report matches and all selected outputs and JSON sidecars still match their recorded hashes. Checking large files can take time. Keep the `sync` folder alongside the exports.

Interrupted clips restart from the beginning. Missing, changed or unverified exports and clips from versions before v1.5 run again with new numbered filenames. Turn off skipping to intentionally render another copy. Resume works whether or not models are kept loaded.

**Keep models loaded between videos** is on by default for folder batches. The worker loads the transformer, VAE and D10 weights once and reuses them. Between clips it frees temporary tensors and moves models out of GPU memory as needed. Expect system RAM to remain in use until the batch finishes or you cancel. If a worker crashes, the next clip starts in a new worker. Disable the checkbox for a separate process per clip. Single uploads always release their worker when finished.

For `concert.mov`, the selected exports use these paths relative to the output directory. Single uploads follow the same naming inside their individual job folders.

| Export | Output |
| --- | --- |
| 16-bit depth master | `depth/concert_depth.mkv` |
| RGB and depth comparison | `compare/concert_compare.mp4` |
| Depth preview | `preview/concert_preview.mp4` |
| 16-bit PNG sequence | `png16/concert_png16.zip` |
| Stereo stretch fill | `stereo/concert_stereo_LRF.mp4` |
| Stereo inpaint | `inpaint/concert_inpaint_LRF.mp4` |
| Rowan3D RGBD | `rgbd/concert_rgbd.mp4` |
| Sync report | `sync/concert_sync.json` |

Stereo uses `LRF` for parallel and `RLF` for cross-eyed. Stereo and RGBD keep matching JSON files beside their videos. If any selected filename already exists, all exports for that clip share a numbered stem such as `concert_2_depth.mkv` and `concert_2_compare.mp4`.

### Diagnostic logs

Starting with v1.4.2, each inference run writes a timestamped file under `logs` in the output folder. A batch shares one file across all clips, including worker restarts. Single uploads use `WanGP/outputs/H3Depth/logs` by default. **Job status** and the WanGP terminal show the path. The terminal also shows progress and failure summaries.

The log keeps clip names, selected settings, runtime and GPU details when available, worker output, tracebacks and the final status. It stays on disk after completion, cancellation or a worker crash. Check for private filenames and paths before sharing. You can delete old logs once the run finishes. Errors before a run starts, such as an invalid input folder, may only appear in the interface.

To follow the newest log in a Jupyter terminal, replace the folder below with the batch output folder. Press Ctrl+C to stop following the log.

```bash
cd /workspace/results/logs && tail -n 100 -f "$(ls -t h3depth-*.log | head -1)"
```

## Verification

From the checkout, run `bash tests/install.sh` for installation and config checks. The ZIP extraction test runs when the archive is present. With default RunPod paths, run the remaining tests separately.

```bash
PYTHONPATH=/workspace/WanGP /opt/wangp/venv/bin/python -m unittest tests.test_d10 tests.test_plugin tests.test_native tests.test_exports tests.test_stereo tests.test_background tests.test_batch tests.test_windows tests.test_linux tests.test_reuse tests.test_sync
```

The native tests use WanGP's transformer and decoder with small random weights and substitute CPU-safe memory planning. The CPU export test uses a generated test clip and synthetic depth. It checks frame counts, audio, 16-bit encoding, stereo and RGBD. To verify inference on a provisioned GPU, process a clip longer than one window, check continuity at the joins, and test the optional 2× and inpainting weights separately.
