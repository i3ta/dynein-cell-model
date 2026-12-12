"""Inspect, annotate, track, and measure experimental cell movies.

See cell_tracking_pilot.md for the workflow. FFmpeg/ffprobe are required;
Python dependencies are already present in the project's locked environment.
All coordinates are full-image pixels: x rightward, y downward, frame zero based.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows, fields=None):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def probe(path):
    if not Path(path).is_file():
        raise ValueError(f"Movie file not found: {path}. Pass the path to an existing video file.")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise ValueError(f"Install {tool} first (brew install ffmpeg / apt install ffmpeg).")
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames,duration:format=duration,size",
         "-of", "json", str(path)], capture_output=True, text=True)
    if result.returncode:
        detail = result.stderr.strip() or f"ffprobe exited with status {result.returncode}"
        raise ValueError(f"Could not read movie {path}: {detail}")
    info = json.loads(result.stdout)
    if not info.get("streams"):
        raise ValueError(f"No video stream in {path}; check that the download is a movie, not HTML.")
    s = info["streams"][0]
    a, b = map(int, s["avg_frame_rate"].split("/"))
    return dict(width=int(s["width"]), height=int(s["height"]),
                frames=int(s["nb_read_frames"]), playback_fps=a / b if b else None,
                bytes=Path(path).stat().st_size,
                playback_duration_seconds=float(info["format"].get("duration", 0)))


def frames(path, meta, start=0, stop=None, stride=1):
    """Stream decoded RGB frames with original frame indices; do not cache the movie."""
    stop = meta["frames"] if stop is None else stop
    vf = f"select=between(n\\,{start}\\,{stop - 1})*not(mod(n-{start}\\,{stride}))"
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", vf,
               "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    size = meta["width"] * meta["height"] * 3
    # A temporary stderr file avoids deadlocks if a damaged video emits many errors.
    import tempfile
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        try:
            for index in range(start, stop, stride):
                chunks, remaining = [], size
                while remaining:
                    chunk = proc.stdout.read(remaining)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    remaining -= len(chunk)
                if remaining:
                    raise ValueError(f"Video ended before frame {index}.")
                yield index, np.frombuffer(b"".join(chunks), np.uint8).reshape(
                    meta["height"], meta["width"], 3).copy()
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
            proc.wait()


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    cfg["movie"] = str((Path(path).resolve().parent / cfg["movie"]).resolve())
    return cfg


def validate(cfg, meta):
    start = cfg.get("start", 0)
    stop = meta["frames"] if cfg.get("stop") is None else cfg["stop"]
    if not (isinstance(start, int) and isinstance(stop, int) and 0 <= start < stop <= meta["frames"]):
        raise ValueError("start/stop must select a nonempty range of original frames (stop exclusive).")
    roi = cfg.get("roi") or [0, 0, meta["width"], meta["height"]]
    if (len(roi) != 4 or any(not isinstance(v, int) for v in roi)
            or not (0 <= roi[0] < roi[0] + roi[2] <= meta["width"]
                    and 0 <= roi[1] < roi[1] + roi[3] <= meta["height"])):
        raise ValueError("roi must be [x, y, width, height] inside the image.")
    for key in ("minutes_per_frame", "um_per_pixel"):
        if cfg.get(key) is not None and (not np.isfinite(cfg[key]) or cfg[key] <= 0):
            raise ValueError(f"{key} must be positive or null.")
    if "time_offset_minutes" in cfg and (
            not np.isfinite(cfg["time_offset_minutes"]) or cfg.get("minutes_per_frame") is None):
        raise ValueError("time_offset_minutes must be finite and requires minutes_per_frame.")
    p = cfg["segmentation"]
    if not (p["background_sigma"] > 0 and p["local_size"] >= 1
            and 0 < p["threshold_quantile"] < 1
            and 0 < p["min_area"] <= p["max_area"]):
        raise ValueError("Invalid segmentation parameters.")
    if (not np.isfinite(cfg["max_jump_px"]) or cfg["max_jump_px"] <= 0
            or not isinstance(cfg["max_gap"], int) or cfg["max_gap"] < 0
            or not np.isfinite(cfg["ambiguity_px"]) or cfg["ambiguity_px"] < 0):
        raise ValueError("max_jump_px must be positive; max_gap an integer and ambiguity_px nonnegative.")
    for name in ("local_size", "closing_iterations", "opening_iterations"):
        if not isinstance(p[name], int) or p[name] < (1 if name == "local_size" else 0):
            raise ValueError(f"segmentation.{name} must be a valid nonnegative integer.")
    return start, stop, roi


def inspect(args):
    movie = args.movie.resolve()
    meta = probe(movie)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    indices = set(np.linspace(0, meta["frames"] - 1, min(12, meta["frames"]), dtype=int))
    sheet = Image.new("RGB", (4 * 320, 3 * 264), "#eeeeee")
    count = 0
    for index, rgb in frames(movie, meta):
        if index not in indices:
            continue
        im = Image.fromarray(rgb)
        im.thumbnail((320, 240))
        x, y = count % 4 * 320, count // 4 * 264
        sheet.paste(im, (x, y))
        ImageDraw.Draw(sheet).text((x + 5, y + 242), f"frame {index}", fill="black")
        count += 1
    sheet.save(out / "contact_sheet.jpg")
    meta["sha256"] = fingerprint(movie)
    meta["decoded_rgb_gib"] = meta["frames"] * meta["width"] * meta["height"] * 3 / 1024**3
    write_json(out / "inventory.json", meta)
    import os
    cfg = dict(movie=os.path.relpath(movie, out), source_url=None, treatment=None,
               calibration_notes="UNVERIFIED: set elapsed minutes/frame and microns/pixel from evidence.",
               minutes_per_frame=None, um_per_pixel=None, start=0, stop=meta["frames"], roi=None,
               max_jump_px=20, max_gap=1, ambiguity_px=3,
               segmentation=dict(background_sigma=20, local_size=5, threshold_quantile=0.85,
                                 closing_iterations=2, opening_iterations=1, min_area=30, max_area=20000))
    # Do not overwrite calibration and tuning on repeated inspection.
    if not (out / "config.json").exists():
        write_json(out / "config.json", cfg)
    print(json.dumps(meta, indent=2))
    print(f"Review {out / 'contact_sheet.jpg'} and edit {out / 'config.json'}")


def annotation_page(args):
    cfg = load_config(args.config)
    meta = probe(cfg["movie"])
    start, stop, _ = validate(cfg, meta)
    if args.stride < 1 or args.max_width < 1:
        raise ValueError("stride and max-width must be positive.")
    samples = []
    for index, rgb in frames(cfg["movie"], meta, start, stop, args.stride):
        im = Image.fromarray(rgb)
        im.thumbnail((args.max_width, args.max_width * meta["height"] // meta["width"]))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        samples.append(dict(frame=index, image=base64.b64encode(buf.getvalue()).decode()))
    data = dict(frames=samples, width=meta["width"], height=meta["height"],
                movie_sha256=fingerprint(cfg["movie"]))
    template = Path(__file__).with_name("cell_tracking_annotator.html").read_text()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(template.replace("/*DATA*/null", json.dumps(data)))
    print(f"Open {args.output} in a browser. Export annotations.json when finished.")


def segment(rgb, cfg, roi):
    x, y, w, h = roi
    gray = rgb[y:y+h, x:x+w].astype(float).mean(axis=2) / 255
    p = cfg["segmentation"]
    residual = gray - ndi.gaussian_filter(gray, p["background_sigma"])
    mean = ndi.uniform_filter(residual, p["local_size"])
    std = np.sqrt(np.maximum(ndi.uniform_filter(residual**2, p["local_size"]) - mean**2, 0))
    mask = std > np.quantile(std, p["threshold_quantile"])
    if p["closing_iterations"] > 0:
        mask = ndi.binary_closing(mask, iterations=p["closing_iterations"])
    mask = ndi.binary_fill_holes(mask)
    if p["opening_iterations"] > 0:
        mask = ndi.binary_opening(mask, iterations=p["opening_iterations"])
    labels, _ = ndi.label(mask)
    objects = []
    for label, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        yy, xx = np.nonzero(labels[sl] == label)
        if not p["min_area"] <= len(xx) <= p["max_area"]:
            continue
        xx, yy = xx + sl[1].start + x, yy + sl[0].start + y
        objects.append(dict(label=label, x=float(xx.mean()), y=float(yy.mean()), area_px=len(xx),
                            bbox_width_px=int(np.ptp(xx) + 1), bbox_height_px=int(np.ptp(yy) + 1),
                            border=bool(xx.min() == x or yy.min() == y
                                        or xx.max() == x+w-1 or yy.max() == y+h-1)))
    return labels, objects


def assign(anchors, objects, gate, ambiguity):
    """Globally one-to-one gated assignment. Ambiguous results remain flagged."""
    if not anchors or not objects:
        return {}
    ids = list(anchors)
    points = np.array([[v["x"], v["y"]] for v in objects])
    dist = np.linalg.norm(np.array([anchors[k] for k in ids])[:, None] - points[None], axis=2)
    costs = np.where(dist <= gate, dist, 1e9)
    rows, cols = linear_sum_assignment(costs)
    result = {}
    for r, c in zip(rows, cols):
        if dist[r, c] > gate:
            continue
        # Row ambiguity catches neighboring detections, column ambiguity competing identities.
        competitors = np.r_[np.delete(dist[r], c), np.delete(dist[:, c], r)]
        uncertain = bool(np.any(competitors <= dist[r, c] + ambiguity))
        result[ids[r]] = (objects[c], uncertain)
    return result


def read_annotations(path, meta, expected_hash):
    data = json.loads(Path(path).read_text())
    if data.get("movie_sha256") != expected_hash:
        raise ValueError("Annotations belong to a different movie (SHA256 mismatch).")
    points = data["points"]
    keys = set()
    for p in points:
        key = (p["track_id"], p["frame"])
        if key in keys or not isinstance(p["track_id"], str) or not p["track_id"].strip():
            raise ValueError("Use one annotation per track/frame and a nonempty track ID.")
        keys.add(key)
        if (p["role"] not in ("seed", "correction", "reference")
                or not isinstance(p["frame"], int) or not 0 <= p["frame"] < meta["frames"]
                or not 0 <= p["x"] < meta["width"] or not 0 <= p["y"] < meta["height"]):
            raise ValueError(f"Invalid annotation: {p}")
    return points


class VideoWriter:
    def __init__(self, path, meta):
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
             f"{meta['width']}x{meta['height']}", "-r", str(meta["playback_fps"] or 10),
             "-i", "pipe:0", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)

    def add(self, rgb):
        self.proc.stdin.write(np.asarray(rgb, np.uint8).tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait():
            raise ValueError("FFmpeg failed while writing review video.")


def track(args):
    cfg = load_config(args.config)
    meta = probe(cfg["movie"])
    start, stop, roi = validate(cfg, meta)
    movie_hash = fingerprint(cfg["movie"])
    points = read_annotations(args.annotations, meta, movie_hash)
    seeds = [p for p in points if p["role"] != "reference" and start <= p["frame"] < stop]
    if not seeds:
        raise ValueError("Add a seed annotation inside the selected frame interval first.")
    if any(not (roi[0] <= p["x"] < roi[0]+roi[2] and roi[1] <= p["y"] < roi[1]+roi[3]) for p in seeds):
        raise ValueError("Seed/correction points must be inside roi.")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    # Export annotations unchanged; reference points are never used for matching.
    write_json(out / "annotations.json", json.loads(args.annotations.read_text()))
    write_json(out / "manifest.json", dict(config=cfg, video=meta, movie_sha256=movie_hash,
               code_sha256=fingerprint(__file__), annotations_sha256=fingerprint(args.annotations),
               coordinate_system="full-frame x right, y down; no stage drift correction",
               measurement="centroid of segmented object; morphology is provisional"))
    states, records, trails = {}, [], {}
    writer = None if args.no_video else VideoWriter(out / "review.mp4", meta)
    try:
        for index, rgb in frames(cfg["movie"], meta, start, stop):
            labels, objects = segment(rgb, cfg, roi)
            for p in seeds:
                if p["frame"] == index:
                    previous = states.get(p["track_id"], {})
                    states[p["track_id"]] = dict(pos=(p["x"], p["y"]), gaps=0, active=True,
                                                generation=previous.get("generation", -1) + 1)
                    trails[p["track_id"]] = []
            anchors = {k: s["pos"] for k, s in states.items() if s["active"]}
            matches = assign(anchors, objects, cfg["max_jump_px"], cfg["ambiguity_px"])
            im = Image.fromarray(rgb)
            draw = ImageDraw.Draw(im)
            draw.rectangle((roi[0], roi[1], roi[0]+roi[2]-1, roi[1]+roi[3]-1), outline="cyan")
            for key, state in states.items():
                row = dict(frame=index, track_id=key, generation=state["generation"], status="needs_seed", x="", y="",
                           area_px="", bbox_width_px="", bbox_height_px="")
                if key in matches:
                    obj, uncertain = matches[key]
                    status = "ambiguous" if uncertain else "border" if obj["border"] else "ok"
                    row.update({k: obj[k] for k in ("x", "y", "area_px", "bbox_width_px", "bbox_height_px")})
                    row["status"] = status
                    if uncertain or obj["border"]:
                        # Stop rather than propagate an uncertain identity or truncated shape.
                        state["active"] = False
                    else:
                        state.update(pos=(obj["x"], obj["y"]), gaps=0)
                    color = "yellow" if status != "ok" else "lime"
                    mask = labels == obj["label"]
                    edge = mask & ~ndi.binary_erosion(mask)
                    arr = np.asarray(im).copy()
                    x, y, w, h = roi
                    arr[y:y+h, x:x+w][edge] = (255, 255, 0) if status != "ok" else (0, 255, 0)
                    im = Image.fromarray(arr)
                    draw = ImageDraw.Draw(im)
                    trails.setdefault(key, []).append((obj["x"], obj["y"]))
                    if len(trails[key]) > 1:
                        draw.line(trails[key][-200:], fill=color, width=2)
                    draw.text((obj["x"]+4, obj["y"]), f"{key}: {status}", fill=color)
                elif state["active"]:
                    state["gaps"] += 1
                    state["active"] = state["gaps"] <= cfg["max_gap"]
                    row["status"] = "missing" if state["active"] else "needs_seed"
                    trails[key] = []
                records.append(row)
            draw.text((5, 5), f"frame {index} | provisional segmentation; verify outlines", fill="yellow")
            if writer:
                writer.add(im)
    finally:
        if writer:
            writer.close()
    write_csv(out / "tracks.csv", records)
    # Evaluate held-out references against automatic centroids; do not conceal failed points.
    lookup = {(r["track_id"], r["frame"]): r for r in records}
    errors = []
    for p in points:
        if p["role"] != "reference" or not start <= p["frame"] < stop:
            continue
        r = lookup.get((p["track_id"], p["frame"]))
        valid = r is not None and r["status"] == "ok"
        error = float(np.hypot(r["x"]-p["x"], r["y"]-p["y"])) if valid else ""
        errors.append(dict(frame=p["frame"], track_id=p["track_id"],
                           status=r["status"] if r else "not_tracked", error_px=error))
    write_csv(out / "reference_errors.csv", errors, ["frame", "track_id", "status", "error_px"])
    print(f"Wrote {out}. Inspect review.mp4; ambiguous/border tracks require a correction seed.")


def contiguous_segments(rows):
    """Never bridge missing, rejected, or nonconsecutive frames in motion statistics."""
    groups, current = [], []
    for r in sorted(rows, key=lambda r: int(r["frame"])):
        if r["status"] != "ok":
            if current:
                groups.append(current)
                current = []
            continue
        if current and (int(r["frame"]) != int(current[-1]["frame"]) + 1
                        or r.get("generation") != current[-1].get("generation")):
            groups.append(current)
            current = []
        current.append(r)
    if current:
        groups.append(current)
    return groups


def pair(args):
    manifest = json.loads((args.run / "manifest.json").read_text())
    cfg = manifest["config"]
    scale, cadence = cfg.get("um_per_pixel"), cfg.get("minutes_per_frame")
    if scale is None or cadence is None:
        raise ValueError("Pairing requires calibrated um_per_pixel and minutes_per_frame in the tracking run.")
    points = read_annotations(args.nucleus, manifest["video"], manifest["movie_sha256"])
    nuclei = {(p["track_id"], p["frame"]): p for p in points}
    excluded = set()
    if args.exclusions:
        with args.exclusions.open(newline="") as stream:
            for row in csv.DictReader(stream):
                start, end = int(row["first_frame_inclusive"]), int(row["last_frame_inclusive"])
                if start < 0 or end < start or end >= manifest["video"]["frames"]:
                    raise ValueError(f"Invalid outline exclusion interval: {row}")
                excluded.update((row["track_id"], frame) for frame in range(start, end + 1))
    with (args.run / "tracks.csv").open(newline="") as stream:
        tracks = list(csv.DictReader(stream))
    track_keys = {(r["track_id"], int(r["frame"])) for r in tracks}
    if len(track_keys) != len(tracks):
        raise ValueError("The centroid table contains duplicate cell/frame rows.")
    paired_by_cell = {}
    for row in tracks:
        name, frame = row["track_id"], int(row["frame"])
        key = name, frame
        if row["status"] == "ok" and key in nuclei and key not in excluded:
            paired_by_cell.setdefault(name, []).append(row)
    pairs = []
    for name, accepted in sorted(paired_by_cell.items()):
        for segment, rows in enumerate(contiguous_segments(accepted)):
            for r in rows:
                frame = int(r["frame"])
                nuc = nuclei[name, frame]
                x, y = float(r["x"]), float(r["y"])
                dx, dy = (nuc["x"] - x) * scale, (nuc["y"] - y) * scale
                pairs.append(dict(track_id=name, frame=frame, segment=segment,
                                  time_min=frame * cadence + cfg.get("time_offset_minutes", 0),
                                  cell_x_px=x, cell_y_px=y, nuc_x_px=nuc["x"], nuc_y_px=nuc["y"],
                                  nuc_minus_cell_x_um=dx, nuc_minus_cell_y_um=dy,
                                  nuc_cell_distance_um=float(np.hypot(dx, dy))))
    if not pairs:
        raise ValueError("No accepted pairs. Use the same cell IDs in both exports and check the review.")
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "pairs.csv", pairs)
    write_json(args.output / "pair_settings.json", dict(
        minutes_per_frame=cadence, spatial_scale_um_per_pixel=scale,
        treatment=cfg.get("treatment"), movie_sha256=manifest["movie_sha256"],
        stage_drift_corrected=False,
        tracking_manifest=str(args.run / "manifest.json"),
        tracks_sha256=fingerprint(args.run / "tracks.csv"),
        nucleus_annotations_sha256=fingerprint(args.nucleus),
        outline_exclusions_sha256=fingerprint(args.exclusions) if args.exclusions else None,
    ))
    print(f"Wrote {len(pairs)} pairs from {len(paired_by_cell)} cells and {len(points)} nucleus marks.")


def motion(points):
    if len(points) < 2:
        return dict(path=0., net=0., directionality=None)
    path = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    net = float(np.linalg.norm(points[-1] - points[0]))
    return dict(path=path, net=net, directionality=net/path if path > 0 else None)


def measure(args):
    run = args.run
    manifest = json.loads((run / "manifest.json").read_text())
    cfg = manifest["config"]
    if args.smooth_minutes and cfg.get("minutes_per_frame") is None:
        raise ValueError("Set minutes_per_frame before requesting smoothing in minutes.")
    if not np.isfinite(args.smooth_minutes) or args.smooth_minutes < 0 or args.window_frames < 2:
        raise ValueError("Smoothing must be nonnegative and window_frames at least 2.")
    if args.axis_degrees is not None and not np.isfinite(args.axis_degrees):
        raise ValueError("axis-degrees must be finite.")
    if args.motion_threshold is not None and (not np.isfinite(args.motion_threshold)
            or args.motion_threshold < 0 or args.axis_degrees is None):
        raise ValueError("A nonnegative motion-threshold requires axis-degrees.")
    interval = cfg.get("minutes_per_frame") or 1
    time_offset = cfg.get("time_offset_minutes", 0)
    scale = cfg.get("um_per_pixel") or 1
    time_unit = "min" if cfg.get("minutes_per_frame") else "frame"
    distance_unit = "um" if cfg.get("um_per_pixel") else "px"
    smooth = max(1, int(round(args.smooth_minutes / interval)))
    if smooth % 2 == 0:
        smooth += 1
    with (run / "tracks.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    summaries, positions, events = [], [], []
    axis = None if args.axis_degrees is None else np.array([
        np.cos(np.deg2rad(args.axis_degrees)), np.sin(np.deg2rad(args.axis_degrees))])
    for key in sorted({r["track_id"] for r in rows}):
        for segment_id, segment_rows in enumerate(contiguous_segments([r for r in rows if r["track_id"] == key])):
            raw = np.array([[float(r["x"]), float(r["y"])] for r in segment_rows]) * scale
            # Only full centered windows; avoid fabricated endpoint velocities from padding.
            if len(raw) < smooth:
                continue
            xy = np.column_stack([np.convolve(raw[:, j], np.ones(smooth)/smooth, mode="valid") for j in (0, 1)])
            half = smooth // 2
            retained = segment_rows[half:len(segment_rows)-half] if half else segment_rows
            for i, (r, point) in enumerate(zip(retained, xy)):
                positions.append(dict(track_id=key, segment=segment_id, frame=int(r["frame"]),
                                      time=int(r["frame"])*interval + time_offset, x=float(point[0]), y=float(point[1]),
                                      speed=float(np.linalg.norm(xy[i]-xy[i-1])/interval) if i else ""))
            for start in range(0, len(xy)-1, args.window_frames-1):
                end = min(start + args.window_frames, len(xy))
                if end-start < 2:
                    continue
                m = motion(xy[start:end])
                summaries.append(dict(track_id=key, segment=segment_id,
                    start_frame=int(retained[start]["frame"]), end_frame=int(retained[end-1]["frame"]),
                    samples=end-start, path=m["path"], net=m["net"], directionality=m["directionality"],
                    mean_speed=m["path"]/((end-start-1)*interval)))
            if axis is not None and args.motion_threshold is not None:
                # Classify nonoverlapping windows using an explicit displacement threshold.
                # Pause windows reset reversal detection; never infer a turn across a gap.
                previous_sign = 0
                for start in range(0, len(xy)-args.window_frames+1, args.window_frames-1):
                    end = start + args.window_frames - 1
                    advance = float((xy[end]-xy[start]) @ axis)
                    sign = int(np.sign(advance)) if abs(advance) > args.motion_threshold else 0
                    events.append(dict(track_id=key, segment=segment_id,
                        start_frame=int(retained[start]["frame"]), end_frame=int(retained[end]["frame"]),
                        advance=advance, state="forward" if sign > 0 else "backward" if sign < 0 else "paused",
                        reversal=bool(sign and previous_sign and sign != previous_sign)))
                    previous_sign = sign
    write_csv(run / "motion_positions.csv", positions, ["track_id", "segment", "frame", "time", "x", "y", "speed"])
    write_csv(run / "motion_windows.csv", summaries, ["track_id", "segment", "start_frame", "end_frame", "samples", "path", "net", "directionality", "mean_speed"])
    write_csv(run / "motion_events.csv", events, ["track_id", "segment", "start_frame", "end_frame", "advance", "state", "reversal"])
    write_json(run / "measurement_settings.json", dict(distance_unit=distance_unit, time_unit=time_unit,
               smoothing_frames=smooth, actual_smoothing_minutes=smooth*interval if cfg.get("minutes_per_frame") else None,
               window_frames=args.window_frames, stage_drift_corrected=False,
               axis_degrees=args.axis_degrees, motion_threshold=args.motion_threshold,
               time_offset_minutes=time_offset,
               accepted_status="ok; manual reference points are excluded", total_rows=len(rows),
               accepted_rows=sum(r["status"] == "ok" for r in rows)))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    for key, seg in sorted({(r["track_id"], r["segment"]) for r in positions}):
        p = [r for r in positions if (r["track_id"], r["segment"]) == (key, seg)]
        ax.plot([r["x"] for r in p], [r["y"] for r in p], label=f"{key}/{seg}")
    ax.set(xlabel=f"x ({distance_unit})", ylabel=f"y ({distance_unit})", title="Accepted track segments (image coordinates)")
    ax.invert_yaxis()
    ax.set_aspect("equal", adjustable="datalim")
    if positions:
        ax.legend()
    fig.savefig(run / "trajectories.png", dpi=150)
    plt.close(fig)
    print(f"Measured {len(positions)} positions; units {distance_unit}/{time_unit}. No drift correction applied.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("inspect", help="Inventory, contact sheet, and editable calibration config")
    p.add_argument("movie", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=inspect)
    p = sub.add_parser("annotate", help="Generate an offline click-to-annotate HTML page")
    p.add_argument("config", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--max-width", type=int, default=1280)
    p.set_defaults(func=annotation_page)
    p = sub.add_parser("track", help="Track seeded objects and export review playback")
    p.add_argument("config", type=Path)
    p.add_argument("annotations", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--no-video", action="store_true")
    p.set_defaults(func=track)
    p = sub.add_parser("measure", help="Measure accepted, contiguous track segments")
    p.add_argument("run", type=Path)
    p.add_argument("--smooth-minutes", type=float, default=0)
    p.add_argument("--window-frames", type=int, default=31)
    p.add_argument("--axis-degrees", type=float, help="Fixed collagen axis: degrees clockwise from image +x")
    p.add_argument("--motion-threshold", type=float, help="Window displacement cutoff in distance units; set above tracking noise")
    p.set_defaults(func=measure)
    p = sub.add_parser("pair", help="Join reviewed cell centroids to separately annotated nucleus marks")
    p.add_argument("run", type=Path, help="Tracking output containing tracks.csv and manifest.json")
    p.add_argument("nucleus", type=Path, help="Annotation export using the same cell IDs as tracks.csv")
    p.add_argument("--exclusions", type=Path, help="CSV of rejected outline ranges")
    p.add_argument("--output", type=Path, required=True)
    p.set_defaults(func=pair)
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
