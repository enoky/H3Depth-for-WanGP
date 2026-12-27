"""Compare decoded frame timelines. All times are relative to the first selected frame."""
from fractions import Fraction
import json
import zipfile

# FFV1 in Matroska uses millisecond timestamps. Allow one tick of rounding.
TOLERANCE = 0.001001


def probe(path, start=0, duration=None):
    """Decode in display order. Keep timestamps only, never the frame pixels."""
    import av
    pts = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate
        origin = Fraction(container.start_time or 0, av.time_base)
        begin = origin + Fraction(str(start))
        end = None if duration is None else begin + Fraction(str(duration))
        if start:
            container.seek(int(begin * av.time_base), backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError("Missing presentation timestamp")
            time = frame.pts * frame.time_base
            if end is not None and time >= end:
                break
            if start and time < begin:
                continue
            if not pts:
                first = time
            elif time <= last:
                raise ValueError("Non-increasing presentation timestamps")
            pts.append(time - first)
            last = time
            length = (getattr(frame, "duration", None) or 0) * frame.time_base
        if not pts:
            raise ValueError("No video frames in the selected range")
        if not length:
            if rate is None and len(pts) < 2:
                raise ValueError("Unknown duration of single-frame input")
            length = 1 / rate if rate else pts[-1] - pts[-2]
        seconds = pts[-1] + length
        info = dict(frames=len(pts), fps=str(rate) if rate else None,
                    video_seconds=round(float(seconds), 6),
                    container_seconds=container.duration / av.time_base if container.duration else None,
                    start_seconds=round(float(first - origin), 6), audio=bool(container.streams.audio))
    return info, pts, seconds


def retime(path, pts, seconds, fps):
    """Remux VFR timestamps onto the encoded packets without re-encoding pixels."""
    import av
    temp = path.with_name("timed-" + path.name)
    tick = Fraction(1, 1000 if path.suffix == ".mkv" else 1000000)
    times = [round(t / tick) for t in (*pts, seconds)]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("Source timestamps are too close for the output time base")
    with av.open(str(path)) as src, av.open(str(temp), "w") as dst:
        streams = {s.index: dst.add_stream_from_template(s) for s in src.streams}
        video = src.streams.video[0]
        streams[video.index].time_base = tick
        start = video.start_time or 0
        for packet in src.demux():
            if packet.pts is None:
                continue
            target = streams[packet.stream.index]
            if packet.stream.type == "video":
                # H.264 packets may arrive out of display order due to B-frames.
                scale = packet.time_base * fps
                i = round((packet.pts - start) * scale)
                j = round((packet.dts - start) * scale) if packet.dts is not None else i
                if not 0 <= i < len(pts) or j >= len(pts):
                    raise ValueError("Unexpected encoded frame index")
                packet.pts = times[i]
                packet.dts = times[j] if j >= 0 else j * times[1]
                packet.duration = times[i + 1] - times[i]
                packet.time_base = tick
            packet.stream = target
            dst.mux(packet)
    temp.replace(path)


def validate(depth, outputs, source, dest):
    """Validate each export before publishing it. PNG sequences have no time base."""
    src, pts, seconds = source
    fps = Fraction(depth["fps"])
    exact = not depth["source"]["resample"]
    decoded = depth["source"].get("decoded_frames", depth["frames"])
    expected = len(pts) if exact else decoded
    report = dict(source=src, mode="source" if exact else "resampled_24fps",
                  expected_frames=expected, decoded_frames=decoded, generated_frames=depth["frames"], outputs={}, errors=[])
    errors = report["errors"]
    if decoded != expected:
        errors.append(f"Read {decoded} frames, expected {expected}")
    if depth["frames"] != expected:
        errors.append(f"Generated {depth['frames']} frames, expected {expected}")
    if not exact:
        pts = [Fraction(i, 1) / fps for i in range(expected)]
        seconds = expected / fps
    variable = any(abs(float(t - i / fps)) > TOLERANCE for i, t in enumerate(pts))
    report["restored_source_timestamps"] = variable and exact
    for kind, path in outputs.items():
        try:
            if kind == "png16":
                with zipfile.ZipFile(path) as archive:
                    names = archive.namelist()
                info = dict(frames=len(names), fps=None, video_seconds=None)
                if sorted(names) != sorted(f"{i:06d}.png" for i in range(len(names))):
                    errors.append("PNG frame numbering is not continuous")
            else:
                if variable and depth["frames"] == expected:
                    retime(path, pts, seconds, fps)
                info, actual, _ = probe(path)
                delta = max(abs(float(a - b)) for a, b in zip(actual, pts))
                info["max_timestamp_error_ms"] = round(delta * 1000, 4)
                info["duration_delta_ms"] = round(1000 * (info["video_seconds"] - float(seconds)), 4)
                if delta > TOLERANCE:
                    errors.append(f"{kind} timestamps differ by up to {delta * 1000:.3f} ms")
            report["outputs"][kind] = info
            if info["frames"] != expected:
                errors.append(f"{kind} has {info['frames']} frames, expected {expected}")
        except (ValueError, OSError, IndexError, zipfile.BadZipFile) as exc:
            errors.append(f"{kind} verification failed: {exc}")
    report["status"] = "failed" if errors else "verified"
    (dest / "sync.json").write_text(json.dumps(report, indent=2))
    return report
