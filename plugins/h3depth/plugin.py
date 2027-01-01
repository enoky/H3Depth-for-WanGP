"""WanGP tab for single-video and folder-based H3Depth jobs."""
from contextlib import closing, nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import traceback
from uuid import uuid4

import gradio as gr
from shared.utils.plugins import WAN2GPPlugin
from shared.utils.process_locks import try_acquire_GPU_ressources, release_GPU_ressources

from . import batch, settings as cfg, stereo

ID = "H3Depth"
VERSION = json.loads(Path(__file__).with_name("plugin_info.json").read_text(encoding="utf-8"))["version"]
# UI-only updates keep verified outputs reusable. Bump when rendering changes.
RENDER_VERSION = "1.5.0"
LABELS = list(cfg.FORMATS)
SBS = [name for name, kind in cfg.FORMATS.items() if kind in ("stretch", "inpaint")]
PACKING = {"Auto": 0, "Normal": 4, "Sharper": 2, "Sharpest": 1}
PROFILES = {"Use WanGP video profile": -1, "0 · Auto": 0, "1 · High RAM / high VRAM": 1,
            "2 · High RAM / low VRAM": 2, "3 · Low RAM / high VRAM": 3,
            "3+ · Very low RAM / high VRAM": 3.5, "4 · Low RAM / low VRAM": 4,
            "4+ · One part at a time": 4.5, "5 · Very low RAM / low VRAM": 5}


def startup_options():
    # MMGP dynamic preload needs the same allocator in the isolated interpreter.
    # Forward only memory options, never WanGP credentials or unrelated flags.
    try:
        from shared.cuda_memory import VRAM_ALLOCATOR
    except ImportError:
        return []
    options = ["--vram-allocator", VRAM_ALLOCATOR]
    for index, arg in enumerate(sys.argv):
        name, sep, value = arg.partition("=")
        if name in ("--max-ram", "--max-vram", "--ram-allocator", "--config"):
            if sep or index + 1 < len(sys.argv):
                options.extend([name, value if sep else sys.argv[index + 1]])
    return options


def memory_settings(host, override):
    profile = override
    if profile == -1:
        getter = getattr(host, "get_default_profile", None)
        config = getattr(host, "server_config", None) or {}
        profile = getter("video") if getter else config.get("video_profile", config.get("profile", 5))
    try:
        profile = float(profile)
    except (TypeError, ValueError):
        profile = 5
    if profile == -1 or profile not in PROFILES.values():
        profile = 5
    budget = getattr(host, "preload_budget", None)
    dynamic = getattr(host, "dynamic_preload", None)
    return dict(profile=profile, preload=int(budget("video")) if budget else 0,
                dynamic=bool(dynamic(int(profile), "video")) if dynamic else profile in (0, 1, 3, 3.5))


def swap_eyes(source, crf):
    try:
        return stereo.swap(source, cfg.OUTPUT, crf)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise gr.Error(f"Eye swap failed. {exc}") from exc


def check(upscale, choices, decoder="Auto", auto_strength=False, auto_convergence=False,
          saved=False, sbs_choices=None):
    if saved:
        choices = sbs_choices or []
    formats = list(dict.fromkeys(cfg.FORMATS[x] for x in choices))
    missing = cfg.missing(upscale, formats, decoder, saved)
    if missing:
        return "Missing or empty files and tools (run setup.sh install after upgrading)\n" + "\n".join(missing)
    paths = cfg.model_paths(upscale, formats, decoder, saved)
    extra = ""
    if auto_strength or auto_convergence:
        if not (cfg.NODES / "auto3d.py").is_file():
            return "Run the updated installer to enable Auto 3D."
        for name in stereo.MODELS:
            path = cfg.MODELS / "h3_auto3d" / name
            extra += f"\n{name} · {'installed' if path.is_file() else 'download on first use'}"
    if saved:
        return "Saved depth · No H3 checkpoints required" + extra
    return f"WanGP Ref2VA Pruned · {paths['unet']}\nVideo VAE · {paths['vae']}{extra}"


def tail(path, start=0):
    with path.open("rb") as stream:
        stream.seek(max(start, path.stat().st_size - 4096))
        return stream.read().decode(errors="replace")


def stop_worker(proc):
    if os.name == "nt":
        # Windows has no killpg. Include the worker's FFmpeg child processes.
        if proc.poll() is None:
            try:
                subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if proc.poll() is None:
                proc.kill()
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait()


def console(message):
    # A disconnected terminal or a legacy Windows encoding must not stop a batch.
    try:
        print(f"[H3Depth] {message}", flush=True)
    except (OSError, UnicodeError, ValueError):
        pass


class Worker:
    """One subprocess per batch or clip. Only send another request after publication."""
    def __init__(self, root, reuse):
        folder = root / "logs"
        if folder.is_symlink():
            raise gr.Error(f"Cannot write H3Depth logs through a symbolic link: {folder}")
        folder.mkdir(mode=0o700, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.log = folder / f"h3depth-{stamp}-{uuid4().hex[:8]}.log"
        # Share the same file position with the child, including on Windows.
        self.stream = self.log.open("xb", buffering=0)
        console(f"Log: {self.log}")
        self.note(f"H3Depth {VERSION} · Python {sys.version.split()[0]} · {sys.platform}")
        self.reuse = reuse
        self.proc = None

    def note(self, message):
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        console(message)
        self.stream.write(f"[{stamp}] {message}\n".encode("utf-8", errors="replace"))

    def close(self):
        try:
            self.stop()
        finally:
            self.stream.close()

    def stop(self, abort=False):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        if proc.stdin:
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
        if not abort and proc.poll() is None:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None or proc.returncode:
            stop_worker(proc)

    def process(self, request, cancel):
        if self.proc and self.proc.poll() is not None:
            self.stop()
        offset = self.log.stat().st_size
        done = request.with_suffix(".done")
        try:
            if self.proc is None:
                args = [str(cfg.PYTHON), "-I", "-X", "utf8", "-X", "faulthandler", "-u",
                        str(Path(__file__).with_name("worker.py")), str(request)]
                if self.reuse:
                    args.append("--batch")
                self.proc = subprocess.Popen(
                    args, stdin=subprocess.PIPE if self.reuse else subprocess.DEVNULL,
                    start_new_session=os.name != "nt", stdout=self.stream, stderr=subprocess.STDOUT)
            else:
                self.proc.stdin.write((json.dumps(str(request)) + "\n").encode("ascii"))
                self.proc.stdin.flush()
            last = None
            while self.proc.poll() is None:
                if self.reuse and done.exists():
                    break
                if cancel.wait(0.4):
                    self.stop(abort=True)
                    return
                for line in reversed(tail(self.log, offset).splitlines()):
                    if line.startswith("H3> "):
                        if line != last:
                            last = line
                            console(line[4:])
                            yield line[4:], None, None
                        break
            detail = tail(self.log, offset)
            if self.proc.returncode or (self.reuse and not done.exists()):
                hint = " Lower the long side or window size." if "out of memory" in detail.lower() else ""
                raise gr.Error(f"H3Depth exited with code {self.proc.returncode}.{hint}\n{detail[-800:]}")
            if not self.reuse:
                self.stop()
            return next((s[4:] for s in reversed(detail.splitlines()) if s.startswith("H3> ")), "")
        except BaseException:
            self.stop(abort=True)
            raise


def execute(job, cancel, worker=None):
    root = Path(job["destination"]) if "destination" in job else cfg.OUTPUT
    root.mkdir(parents=True, exist_ok=True)
    if cancel.is_set():
        yield "Cancelled", None, None
        return
    with (nullcontext(worker) if worker else closing(Worker(root, False))) as active:
        # Do not dump environment variables, command lines or auth settings.
        keys = ("formats", "rate", "size", "dimensions", "window", "context", "upscale",
                "auto_strength", "auto_convergence", "reuse", "memory")
        settings = {k: job[k] for k in keys if k in job}
        name = json.dumps(Path(job["source"]).name, ensure_ascii=False)
        active.note(f"Starting {name} {json.dumps(settings)}")
        try:
            for message, preview, files in run_clip(job, root, cancel, active):
                if message == "Cancelled" or message.startswith("Complete"):
                    active.note(message)
                yield f"{message}\nLog: {active.log}", preview, files
        except GeneratorExit:
            active.note("Job stream closed")
            raise
        except Exception as exc:
            detail = getattr(exc, "message", str(exc))
            active.note("Failed\n" + (detail if isinstance(exc, gr.Error) else traceback.format_exc()))
            if worker is not None:
                raise
            raise gr.Error(f"{detail}\nLog: {active.log}") from exc


def run_clip(job, root, cancel, active):
    with tempfile.TemporaryDirectory(dir=root, prefix=".h3depth-") as folder:
        work = Path(folder)
        request = work / "request.json"
        request.write_text(json.dumps(job))
        profile = job.get("memory", {}).get("profile", 5)
        message = "Starting SBS from saved depth" if job.get("master") else f"Starting H3Depth · Profile {profile:g}"
        yield message, None, None
        if cancel.is_set():
            yield "Cancelled", None, None
            return
        summary = yield from active.process(request, cancel)
        if cancel.is_set():
            yield "Cancelled", None, None
            return
        report = work / "sync.json"
        if report.exists():
            errors = json.loads(report.read_text())["errors"]
            if errors:
                saved, = batch.publish(work, root, dict(job, formats=[]))
                raise gr.Error(f"Sync check failed. {errors[0]} Report: {saved}")
        if "destination" in job:
            batch.publish(work, root, job)
            yield f"Complete · {summary}", None, None
        else:
            # Publish the whole single-video directory atomically for Gradio.
            staged = work / "exports"
            paths = batch.publish(work, staged, job)
            dest = root / uuid4().hex
            staged.rename(dest)
            files = [str(dest / p.relative_to(staged)) for p in paths]
            kinds = ("stereo", "inpaint") if job.get("master") else ("compare", "preview")
            preview = next((p for kind in kinds for p in files
                            if Path(p).parent.name == kind and p.endswith(".mp4")), None)
            yield f"Complete · {summary}", preview, files


def execute_batch(job, videos, destination, cancel):
    destination.mkdir(parents=True, exist_ok=True)
    with closing(Worker(destination, bool(job.get("reuse")))) as worker:
        worker.note(f"Batch of {len(videos)} clips")
        try:
            summary = yield from batch_items(job, videos, destination, cancel, worker)
        except Exception:
            worker.note("Batch stopped\n" + traceback.format_exc())
            raise
        worker.note(summary)
    yield f"{summary}\nLog: {worker.log}", None, None


def batch_items(job, videos, destination, cancel, worker):
    failed = []
    completed = skipped = 0
    index_by_key = batch.verified_reports(destination) if job.get("resume") else {}
    total = len(videos)
    for index, video in enumerate(videos, 1):
        if cancel.is_set():
            break
        item = dict(job, source=str(video), destination=str(destination))
        try:
            if job.get("depth_dir"):
                master = Path(job["depth_dir"]) / f"{video.stem}_depth.mkv"
                if master.is_symlink() or not master.is_file():
                    raise ValueError(f"Missing or unsafe depth master: {master}")
                item["master"] = str(master)
            if job.get("resume") is not None:
                yield f"[{index}/{total}] Checking {video.name}\nLog: {worker.log}", None, None
                if cancel.is_set():
                    break
                signature_job = dict(job, master=item["master"]) if "master" in item else job
                key = batch.signature(signature_job, video, RENDER_VERSION, cancel)
                item["signature"] = key
                matched = batch.completed(index_by_key, destination, job, key, cancel)
                if cancel.is_set():
                    break
                if matched:
                    skipped += 1
                    message = f"[{index}/{total}] Skipped verified {video.name} · {matched.name}"
                    worker.note(message)
                    yield f"{message}\nLog: {worker.log}", None, None
                    continue
            for message, _, _ in execute(item, cancel, worker):
                yield f"[{index}/{total}] {video.name} · {len(failed)} failed · {message}", None, None
            if message.splitlines()[0] == "Cancelled":
                break
            completed += 1
        except (gr.Error, OSError, ValueError) as exc:
            detail = str(getattr(exc, "message", exc)).strip() or type(exc).__name__
            reason = detail.splitlines()[-1]
            failed.append(f"{video.name} — {reason}")
            worker.note(f"Clip failed: {failed[-1]}")
            yield f"[{index}/{total}] Failed · {failed[-1]}\nLog: {worker.log}", None, None
    status = "Cancelled" if cancel.is_set() else "Batch finished"
    summary = f"{status} · {completed + skipped}/{total} completed · {skipped} reused · {len(failed)} failed\nSaved to {destination}"
    return "\n".join([summary, *failed])


# Shared order for Gradio inputs and restoration. Never retain the session state,
# uploaded source, request object or host startup arguments in a batch snapshot.
BATCH_FIELDS = (
    "start end rate size window context blend seed packing sensitivity upscale choices audio invert debug "
    "layout strength convergence size3d folder_mode input_dir output_dir profile reuse depth_audio "
    "decoder fast_head width height auto_strength auto_convergence lo hi mode stability guard overlays "
    "smooth edge grow shrink inpaint_size crf resume saved depth_dir sbs_choices"
).split()


class BackgroundBatch:
    """Own the inference iterator independently of every Gradio subscriber."""
    def __init__(self, owner, cancel, settings):
        self.settings = settings
        self.owner = owner
        self.cancel = cancel
        self.condition = threading.Condition()
        self.message = "Starting background batch"
        self.done = False

    def update(self, message, done=False):
        with self.condition:
            self.message = message
            self.done = done
            self.condition.notify_all()

    def run(self, state, job, videos, destination):
        final = "Batch stopped"
        try:
            for message, _, _ in execute_batch(job, videos, destination, self.cancel):
                final = message
                if not message.startswith(("Batch finished", "Cancelled ·")):
                    self.update(message)
        except Exception as exc:
            console(traceback.format_exc())
            final = f"Batch stopped · {exc}\nLogs: {destination / 'logs'}"
        finally:
            try:
                release_GPU_ressources(state, ID)
            except Exception as exc:
                console(traceback.format_exc())
                final += f"\nFailed to release the WanGP GPU lock: {exc}"
            self.update(final, done=True)

    def snapshot(self):
        with self.condition:
            message = self.message
            if self.cancel.is_set() and not self.done:
                message = "Stopping background batch…\n" + message
            return message, gr.update(active=not self.done)


class H3DepthPlugin(WAN2GPPlugin):
    def setup_ui(self):
        self.jobs = {}
        self.background = None
        self.guard = threading.Lock()
        self.request_component("state")
        for name in ("release_model", "get_default_profile", "server_config", "preload_budget", "dynamic_preload"):
            self.request_global(name)
        self.add_tab(tab_id=ID, label=ID, component_constructor=self.build)

    def owned_batch(self, request):
        run = self.background
        if run and run.owner == getattr(request, "username", None):
            return run
        return None

    def poll_batch(self, request: gr.Request):
        run = self.owned_batch(request)
        if run is None or self.jobs:
            return gr.skip(), gr.update(active=False)
        return run.snapshot()

    def restore_batch(self, request: gr.Request):
        run = self.owned_batch(request)
        if run is None or run.done:
            return [gr.skip() for _ in range(len(BATCH_FIELDS) + 4)]
        return self.batch_view(run)

    def reconnect(self, request: gr.Request):
        run = self.owned_batch(request)
        if run is None:
            raise gr.Error("No background batch for this account in this WanGP process.")
        if self.jobs:
            raise gr.Error("Wait for the current single upload to finish.")
        return self.batch_view(run)

    @staticmethod
    def batch_view(run):
        return [*run.snapshot(), gr.update(visible=False), gr.update(visible=True), *run.settings]

    def cancel(self, request: gr.Request):
        with self.guard:
            event = self.jobs.get(request.session_hash)
            run = self.background
            if run and not run.done and run.owner == getattr(request, "username", None):
                run.cancel.set()
                return "Stopping background batch…"
            if event:
                event.set()
                return "Cancelling…"
        return gr.skip()

    def generate(self, state, source, start, end, rate, size, window, context, blend,
                 seed, packing, sensitivity, upscale, choices, audio, invert, debug,
                 layout, strength, convergence, size3d, folder_mode, input_dir, output_dir,
                 profile, reuse, depth_audio, request: gr.Request, decoder="Auto", fast_head=True,
                 width=0, height=0, auto_strength=False, auto_convergence=False, lo=1, hi=8,
                 mode="follow", stability="medium", guard=False, overlays=None, smooth=1,
                 edge=2, grow=1, shrink=0, inpaint_size=1280, crf=16, resume=True,
                 saved=False, depth_dir="", sbs_choices=None, depth_file=None):
        if saved:
            if not sbs_choices or any(name not in SBS for name in sbs_choices):
                raise gr.Error("Select at least one SBS export.")
            if not folder_mode and (not depth_file or not Path(depth_file).is_file()):
                raise gr.Error("Upload the matching 16-bit depth MKV.")
            if folder_mode:
                depth_dir = (depth_dir or "").strip() or str(Path(output_dir) / "depth")
                if not Path(depth_dir).is_absolute() or not Path(depth_dir).is_dir():
                    raise gr.Error("Enter the absolute folder containing the saved *_depth.mkv files.")
            width = height = 0
            debug = False
        if not saved and not choices:
            raise gr.Error("Select at least one export.")
        if not folder_mode and (not source or not Path(source).is_file()):
            raise gr.Error("Upload a video and select at least one export.")
        selected = sbs_choices if saved else choices
        formats = list(dict.fromkeys(cfg.FORMATS[x] for x in selected))
        if folder_mode:
            try:
                videos, destination = batch.discover(input_dir, output_dir, formats)
                if saved:
                    if len({v.stem.casefold() for v in videos}) != len(videos):
                        raise ValueError("Duplicate source names. Use unique stems or render each pair separately.")
                    if not any((Path(depth_dir) / f"{v.stem}_depth.mkv").is_file() for v in videos):
                        raise ValueError("No matching masters. Pair clip.mp4 with clip_depth.mkv.")
            except (ValueError, OSError) as exc:
                raise gr.Error(str(exc)) from exc
        if bool(width) != bool(height) or width % 32 or height % 32:
            raise gr.Error("Set both dimensions to multiples of 32 or leave both at zero.")
        if not set(formats).intersection({"stretch", "inpaint", "compare"}):
            auto_strength = auto_convergence = False
            overlays = []
        if auto_strength and not lo <= strength <= hi:
            raise gr.Error("Set the typical strength between the automatic minimum and maximum.")
        if (width or auto_strength or auto_convergence or overlays) and not (cfg.NODES / "auto3d.py").is_file():
            raise gr.Error("Run the updated installer to enable the new Rowan tools.")
        if cfg.missing(upscale, formats, decoder, saved):
            raise gr.Error(check(upscale, choices, decoder, auto_strength, auto_convergence, saved, sbs_choices))
        job = dict(paths=cfg.model_paths(upscale, formats, decoder, saved), start=start, end=end, rate=rate,
                   formats=formats, audio=audio, debug=debug, memory={}, startup=[],
                   cross=layout == "Cross-eyed", strength=strength, convergence=convergence,
                   size3d=int(size3d),
                   auto_strength=auto_strength, auto_convergence=auto_convergence,
                   lo=lo, hi=hi, mode=mode, stability=stability, guard=guard,
                   overlays=overlays or [], smooth=smooth, edge=int(edge), grow=int(grow),
                   shrink=int(shrink), inpaint_size=int(inpaint_size), crf=int(crf),
                   reuse=folder_mode and reuse)
        if not saved:
            job.update(size=int(size), window=int(window), context=int(context), blend=int(blend),
                       seed=int(seed), packing=PACKING[packing], sensitivity=sensitivity,
                       upscale=upscale, depth_audio=depth_audio, invert=invert,
                       dimensions=[int(width), int(height)] if width else None,
                       memory=memory_settings(self, profile), startup=startup_options())
            job["memory"]["fast_head"] = fast_head
        else:
            if folder_mode:
                job["depth_dir"] = str(Path(depth_dir).resolve())
            else:
                job["master"] = str(Path(depth_file).resolve())
        cancel = threading.Event()
        with self.guard:
            if self.jobs or (self.background and not self.background.done):
                raise gr.Error("H3Depth is busy. Use Reconnect to batch to follow an active folder run.")
            if not try_acquire_GPU_ressources(state, ID, ID):
                raise gr.Error("WanGP is using the GPU. Try again after the current job finishes.")
            try:
                if getattr(self, "release_model", None):
                    self.release_model()
                if folder_mode:
                    job["resume"] = resume
                    values = locals()
                    settings = tuple(values[name] for name in BATCH_FIELDS)
                    run = BackgroundBatch(getattr(request, "username", None), cancel, settings)
                    thread = threading.Thread(target=run.run, args=(state, job, videos, destination),
                                              name="H3Depth batch", daemon=True)
                    thread.start()
                    self.background = run
                else:
                    self.jobs[request.session_hash] = cancel
            except BaseException:
                release_GPU_ressources(state, ID)
                raise

        if folder_mode:
            # Finish the submission promptly. Progress uses independent HTTP requests.
            message, timer = run.snapshot()
            yield message, None, None, timer
            return
        try:
            job["source"] = str(Path(source).resolve())
            for result in execute(job, cancel):
                yield (*result, gr.update(active=False))
        finally:
            with self.guard:
                self.jobs.pop(request.session_hash, None)
                release_GPU_ressources(state, ID)

    def build(self):
        gr.Markdown("## MiniMax H3 · Video depth\nNear is bright and far is dark. "
                    "Depth is relative across the clip. [Review the MiniMax H3 license](https://platform.minimax.io/h3-license).")
        with gr.Row():
            with gr.Column():
                saved = gr.Checkbox(label="Render SBS from saved depth", value=False,
                                    info="Pair the original with a near-white 16-bit depth MKV. Match the original time range and frame rate.")
                folder_mode = gr.Checkbox(label="Batch process a folder", value=False)
                source = gr.File(label="Source video", file_types=["video"], type="filepath")
                depth_file = gr.File(label="Saved depth master · MKV", file_types=[".mkv"], type="filepath", visible=False)
                with gr.Group(visible=False) as folders:
                    depth_dir = gr.Textbox(label="Saved depth folder", visible=False,
                                           info="Match clip.mp4 to clip_depth.mkv. Blank uses the output folder’s depth subfolder.")
                    input_dir = gr.Textbox(label="Input folder", placeholder=r"C:\Videos" if os.name == "nt" else "/workspace/videos",
                                           info="Videos directly inside this folder on the WanGP server.")
                    output_dir = gr.Textbox(label="Output folder", placeholder=r"C:\Results" if os.name == "nt" else "/workspace/results",
                                            info="Each export type gets its own subfolder. Existing files are kept.")
                    resume = gr.Checkbox(value=True, label="Skip verified clips on resume",
                                         info="Checks source, settings and saved exports. Turn off to create new numbered copies.")
                    gr.Markdown("Folder jobs continue after disconnect. Refreshing restores the running batch. Use **Reconnect to batch** to reload its settings manually.")
                    reuse = gr.Checkbox(label="Keep models loaded between videos", value=True,
                                        info="Reuse weights until the batch ends. Disable for a fresh worker per clip.")
                folder_mode.change(lambda enabled: (gr.update(visible=not enabled), gr.update(visible=enabled)),
                                   folder_mode, [source, folders], queue=False, api_name=False)
                with gr.Row():
                    start = gr.Textbox(value="0", label="Start · seconds or hh:mm:ss")
                    end = gr.Textbox(value="end", label="End")
                    rate = gr.Radio([("Source · frame exact", "Source"), ("24 fps · resample", "24 fps")],
                                    value="Source", label="Frame rate")
                with gr.Group() as inference:
                    size = gr.Slider(256, 2048, 1280, step=32, label="Processing long side · px")
                    window = gr.Slider(22, 362, 124, step=17, label="Window · frames",
                                       info="Reduce either slider to use less VRAM.")
                    profile = gr.Dropdown(list(PROFILES.items()), value=-1, label="Transformer memory profile",
                                          info="Applies to this run only. The VAE uses separate memory management.")
                    upscale = gr.Checkbox(label="2× depth head")
                    with gr.Accordion("Decoder and exact dimensions", open=False):
                        decoder = gr.Radio(["Auto", "INT8", "FP16"], value="Auto", label="Video VAE",
                                           info="Auto prefers WanGP INT8 ConvRot. FP16 requires the separate FP16 file.")
                        fast_head = gr.Checkbox(value=True, label="Fast BF16 depth head",
                                                info="Uses the standard head on unsupported devices.")
                        gr.Markdown("Leave both dimensions at zero to preserve aspect ratio. Exact dimensions override the long side and may stretch the image.")
                        with gr.Row():
                            width = gr.Slider(0, 4096, 0, step=32, label="Width")
                            height = gr.Slider(0, 4096, 0, step=32, label="Height")
                    with gr.Accordion("Motion and continuity", open=False):
                        context = gr.Radio([2, 7, 12, 17], value=12, label="Context · latents")
                        blend = gr.Slider(0, 15, 5, step=1, label="Handover · latents")
                        seed = gr.Number(value=42, precision=0, minimum=0, maximum=4294967295, label="Seed")
                        packing = gr.Radio(list(PACKING), value="Auto", label="Motion detail")
                        sensitivity = gr.Slider(0.25, 4, 1, step=0.05, label="Auto sensitivity")
            with gr.Column():
                sbs_choices = gr.CheckboxGroup(SBS, value=SBS[:1], label="SBS exports", visible=False)
                choices = gr.CheckboxGroup(LABELS, value=LABELS[:2], label="Exports")
                audio = gr.Checkbox(value=True, label="Audio for comparison, stereo and RGBD")
                depth_audio = gr.Checkbox(value=False, label="Audio for depth MKV and preview",
                                           info="Leave off for editing. AAC padding can add time at every cut.")
                invert = gr.Checkbox(label="Invert depth exports")
                debug = gr.Checkbox(label="Show window and motion overlay in comparison and stereo")
                with gr.Accordion("Stereo and RGBD", open=False):
                    layout = gr.Radio(["Parallel", "Cross-eyed"], value="Parallel", label="Stereo layout")
                    strength = gr.Slider(0.1, 40, 5, step=0.1, label="Strength · %")
                    convergence = gr.Slider(0, 1, 0.5, step=0.01, label="Convergence",
                                            info="Stereo exports automatically crop both eyes to hide stretched borders.")
                    size3d = gr.Slider(0, 8192, 0, step=2, label="Output long side · 0 keeps source size")
                    smooth = gr.Slider(0, 5, 1, step=0.1, label="Depth smoothing · px")
                    edge = gr.Slider(0, 12, 2, step=1, label="Edge fix")
                    grow = gr.Slider(0, 16, 1, step=1, label="Grow foreground")
                    shrink = gr.Slider(0, 16, 0, step=1, label="Shrink foreground")
                    inpaint_size = gr.Slider(256, 4096, 1280, step=32, label="Inpaint size")
                    crf = gr.Slider(0, 40, 16, step=1, label="Stereo and RGBD CRF · lower is higher quality")
                with gr.Accordion("Auto 3D and diagnostic overlays", open=False):
                    gr.Markdown("For stereo and comparison exports. Automatic controls download about 610 MB on first use. RGBD uses manual values.")
                    auto_strength = gr.Checkbox(value=False, label="Automatic strength", info="Strength above controls medium shots.")
                    with gr.Row():
                        lo = gr.Slider(0, 30, 1, step=0.5, label="Minimum strength")
                        hi = gr.Slider(0, 30, 8, step=0.5, label="Maximum strength")
                    auto_convergence = gr.Checkbox(value=False, label="Automatic convergence", info="At 0.5 the subject sits at screen depth.")
                    guard = gr.Checkbox(label="Keep side edges behind the screen during automatic convergence")
                    mode = gr.Radio(["follow", "per shot", "never jumps"], value="follow", label="Adaptation")
                    stability = gr.Radio(["low", "medium", "high", "very high"], value="medium", label="Stability")
                    overlays = gr.CheckboxGroup(["strength", "convergence", "focus"], label="Burn into stereo and comparison")
                verify = gr.Button("Check requirements")
                report = gr.Textbox(label="Requirements", interactive=False, value=check(False, LABELS[:2]))
                with gr.Row():
                    run = gr.Button("Generate depth", variant="primary")
                    reconnect = gr.Button("Reconnect to batch")
                    stop = gr.Button("Cancel")
        status = gr.Textbox(label="Job status", interactive=False, info="Each run saves a diagnostic log in the output folder under logs.")
        preview = gr.Video(label="Video preview", interactive=False)
        files = gr.File(label="Downloads", file_count="multiple", interactive=False)
        with gr.Accordion("Swap eyes in a finished side-by-side video", open=False):
            swap_source = gr.File(label="Side-by-side video", file_types=["video"], type="filepath")
            swap_button = gr.Button("Swap left and right")
            swapped = gr.File(label="Swapped MP4")
            swap_button.click(swap_eyes, [swap_source, crf], swapped, api_name=False)
        def mode_controls(saved, folder_mode, sbs_choices, upscale, choices, decoder, auto_strength, auto_convergence):
            return (gr.update(visible=saved and not folder_mode), gr.update(visible=saved),
                    gr.update(visible=saved), *[gr.update(visible=not saved) for _ in range(5)],
                    gr.update(value="Render SBS" if saved else "Generate depth"),
                    check(upscale, choices, decoder, auto_strength, auto_convergence, saved, sbs_choices))

        gr.on(triggers=[saved.change, folder_mode.change], fn=mode_controls,
              inputs=[saved, folder_mode, sbs_choices, upscale, choices, decoder, auto_strength, auto_convergence],
              outputs=[depth_file, depth_dir, sbs_choices, inference, choices, depth_audio, invert, debug, run, report],
              queue=False, api_name=False)
        verify.click(check, [upscale, choices, decoder, auto_strength, auto_convergence, saved, sbs_choices], report, queue=False)
        stop.click(self.cancel, outputs=status, queue=False, api_name=False)
        timer = gr.Timer(2, active=False)
        controls = locals()
        fields = [controls[name] for name in BATCH_FIELDS]
        view = [status, timer, source, folders, *fields]
        options = dict(queue=False, show_progress="hidden", api_name=False)
        gr.context.get_blocks_context().root_block.load(self.restore_batch, outputs=view, **options)
        reconnect.click(self.reconnect, outputs=view, **options)
        timer.tick(self.poll_batch, outputs=[status, timer], **options)
        run.click(self.generate, [self.state, source, *fields, depth_file], [status, preview, files, timer],
                  concurrency_limit=None, api_name=False)
