"""WanGP tab. Inference and all ComfyUI imports live in worker.py."""
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import threading
from uuid import uuid4

import gradio as gr
from shared.utils.plugins import WAN2GPPlugin
from shared.utils.process_locks import try_acquire_GPU_ressources, release_GPU_ressources

from . import settings as cfg

ID = "H3Depth"
LABELS = list(cfg.FORMATS)
PACKING = {"Auto": 0, "Normal": 4, "Sharper": 2, "Sharpest": 1}


def check(upscale, choices):
    formats = [cfg.FORMATS[x] for x in choices]
    missing = cfg.missing(upscale, formats)
    if missing:
        return "Missing or empty files and tools (run setup.sh install after upgrading)\n" + "\n".join(missing)
    paths = cfg.model_paths(upscale, formats)
    return f"WanGP Ref2VA Pruned · {paths['unet']}\nVideo VAE · {paths['vae']}"


def tail(path):
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 4096))
        return stream.read().decode(errors="replace")


def execute(job, cancel):
    cfg.OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cfg.OUTPUT) as folder:
        work = Path(folder)
        request = work / "request.json"
        request.write_text(json.dumps(job))
        log = work / "worker.log"
        last = "Starting H3Depth"
        yield last, None, None
        with log.open("wb") as out:
            proc = subprocess.Popen(
                [str(cfg.PYTHON), "-I", "-u", str(Path(__file__).with_name("worker.py")), str(request)],
                start_new_session=True, stdout=out, stderr=subprocess.STDOUT)
            try:
                while proc.poll() is None:
                    if cancel.wait(0.5):
                        break
                    for line in reversed(tail(log).splitlines()):
                        if line.startswith("H3> "):
                            if line != last:
                                last = line
                                yield line[4:], None, None
                            break
            finally:
                # The process group also owns any active ffmpeg readers and writers.
                if proc.poll() is None or proc.returncode:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
        if cancel.is_set():
            yield "Cancelled", None, None
            return
        if proc.returncode:
            detail = tail(log)
            print(detail, flush=True)
            hint = " Lower the long side or window size." if "out of memory" in detail.lower() else ""
            raise gr.Error(f"H3Depth exited with code {proc.returncode}.{hint}\n{detail[-800:]}")
        request.unlink()
        summary = next((s[4:] for s in reversed(tail(log).splitlines()) if s.startswith("H3> ")), "")
        log.unlink()
        if not any(work.iterdir()) or any(p.stat().st_size == 0 for p in work.iterdir()):
            raise gr.Error("The worker produced incomplete output.")
        dest = cfg.OUTPUT / uuid4().hex
        for side in work.glob("*.json"):
            data = json.loads(side.read_text())
            data["output"] = Path(data["output"]).name
            data["input"] = Path(job["source"]).name
            side.write_text(json.dumps(data, indent=2))
        work.rename(dest)
        files = sorted(str(p) for p in dest.iterdir())
        preview = next((str(dest / name) for name in ("compare.mp4", "preview.mp4")
                        if (dest / name).exists()), None)
        yield f"Complete · {summary}", preview, files


class H3DepthPlugin(WAN2GPPlugin):
    def setup_ui(self):
        self.jobs = {}
        self.request_component("state")
        self.request_global("release_model")
        self.add_tab(tab_id=ID, label=ID, component_constructor=self.build)

    def cancel(self, request: gr.Request):
        event = self.jobs.get(request.session_hash)
        if event:
            event.set()

    def generate(self, state, source, start, end, rate, size, window, context, blend,
                 seed, packing, sensitivity, upscale, choices, audio, invert, debug,
                 layout, strength, convergence, size3d, request: gr.Request):
        if not source or not Path(source).is_file() or not choices:
            raise gr.Error("Upload a video and select at least one export.")
        formats = [cfg.FORMATS[x] for x in choices]
        if cfg.missing(upscale, formats):
            raise gr.Error(check(upscale, choices))
        job = dict(paths=cfg.model_paths(upscale, formats), source=str(Path(source).resolve()), start=start, end=end, rate=rate,
                   size=int(size), window=int(window), context=int(context), blend=int(blend),
                   seed=int(seed), packing=PACKING[packing], sensitivity=sensitivity,
                   upscale=upscale, formats=formats, audio=audio, invert=invert, debug=debug,
                   cross=layout == "Cross-eyed", strength=strength, convergence=convergence,
                   size3d=int(size3d))
        if not try_acquire_GPU_ressources(state, ID, ID):
            raise gr.Error("WanGP is using the GPU. Try again after the current job finishes.")
        try:
            cancel = self.jobs[request.session_hash] = threading.Event()
            if getattr(self, "release_model", None):
                self.release_model()
            yield from execute(job, cancel)
        finally:
            self.jobs.pop(request.session_hash, None)
            release_GPU_ressources(state, ID)

    def build(self):
        gr.Markdown("## MiniMax H3 · Video depth\nNear is bright and far is dark. "
                    "Depth is relative across the clip. [Review the MiniMax H3 license](https://platform.minimax.io/h3-license).")
        with gr.Row():
            with gr.Column():
                source = gr.File(label="Source video", file_types=["video"], type="filepath")
                with gr.Row():
                    start = gr.Textbox(value="0", label="Start · seconds or hh:mm:ss")
                    end = gr.Textbox(value="end", label="End")
                    rate = gr.Radio(["24 fps", "Source"], value="24 fps", label="Frame rate")
                size = gr.Slider(256, 2048, 1280, step=32, label="Processing long side · px")
                window = gr.Slider(22, 362, 124, step=17, label="Window · frames",
                                   info="Reduce either slider to use less VRAM.")
                upscale = gr.Checkbox(label="2× depth head")
                with gr.Accordion("Motion and continuity", open=False):
                    context = gr.Radio([2, 7, 12, 17], value=12, label="Context · latents")
                    blend = gr.Slider(0, 15, 5, step=1, label="Handover · latents")
                    seed = gr.Number(value=42, precision=0, minimum=0, maximum=4294967295, label="Seed")
                    packing = gr.Radio(list(PACKING), value="Auto", label="Motion detail")
                    sensitivity = gr.Slider(0.25, 4, 1, step=0.05, label="Auto sensitivity")
            with gr.Column():
                choices = gr.CheckboxGroup(LABELS, value=LABELS[:2], label="Exports")
                audio = gr.Checkbox(value=True, label="Include source audio")
                invert = gr.Checkbox(label="Invert depth exports")
                debug = gr.Checkbox(label="Show window and motion overlay in comparison")
                with gr.Accordion("Stereo and RGBD", open=False):
                    layout = gr.Radio(["Parallel", "Cross-eyed"], value="Parallel", label="Stereo layout")
                    strength = gr.Slider(0.1, 40, 5, step=0.1, label="Strength · %")
                    convergence = gr.Slider(0, 1, 0.5, step=0.01, label="Convergence",
                                            info="Stereo exports automatically crop both eyes to hide stretched borders.")
                    size3d = gr.Slider(0, 4096, 0, step=32, label="Output long side · 0 keeps source size")
                verify = gr.Button("Check requirements")
                report = gr.Textbox(label="Requirements", interactive=False, value=check(False, LABELS[:2]))
                with gr.Row():
                    run = gr.Button("Generate depth", variant="primary")
                    stop = gr.Button("Cancel")
        status = gr.Textbox(label="Job status", interactive=False)
        preview = gr.Video(label="Comparison or depth preview", interactive=False)
        files = gr.File(label="Downloads", file_count="multiple", interactive=False)
        verify.click(check, [upscale, choices], report, queue=False)
        stop.click(self.cancel, queue=False, api_name=False)
        run.click(self.generate, [self.state, source, start, end, rate, size, window, context,
                  blend, seed, packing, sensitivity, upscale, choices, audio, invert, debug,
                  layout, strength, convergence, size3d], [status, preview, files],
                  concurrency_limit=1, api_name=False)
