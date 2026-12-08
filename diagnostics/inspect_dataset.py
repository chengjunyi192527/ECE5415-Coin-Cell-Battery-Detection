"""Inspect detector-screen clips without training or filtering."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image, ImageDraw


HERE = Path(__file__).resolve().parent
SIZE = (240, 142)
PREVIEW_TIMES = (0.5, 2.5, 4.5, 6.5, 8.5)
ROI = json.loads((HERE / "roi_candidate.json").read_text(encoding="utf-8"))
GROUPS = {"Battery/CR1620", "Battery/CR1632", "Battery/CR2032",
          "Coin/Nickel", "Coin/Penny", "Coin/Quarter", "Empty"}


def command(*args):
    return subprocess.run(args, capture_output=True, check=True).stdout


def probe(path):
    fields = ("stream=codec_name,pix_fmt,width,height,avg_frame_rate,r_frame_rate,"
              "time_base,start_time,duration,nb_frames,has_b_frames:packet=pts,duration:"
              "format=duration:format_tags=creation_time,encoder")
    return json.loads(command("ffprobe", "-v", "error", "-select_streams", "v:0",
                              "-show_entries", fields, "-of", "json", str(path)))


def decode(path, size):
    w, h = size
    raw = command("ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1",
                  "-i", str(path), "-map", "0:v:0", "-an", "-filter_threads", "1",
                  "-vf", f"scale={w}:{h}", "-fps_mode", "passthrough",
                  "-pix_fmt", "rgb24", "-f", "rawvideo", str("-"))
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w, 3)


def pixel_box(region, width, height):
    return tuple(round(v * (width if i % 2 == 0 else height))
                 for i, v in enumerate(region))


def color_masks(rgb):
    """Illustrative channel-contrast rules; thresholds require manual validation."""
    red, green, blue = (rgb[..., channel].astype(np.int16) for channel in range(3))
    return ((red - green >= 28) & (red - blue >= 10),
            (blue - red >= 25) & (green - red >= 5) & (blue >= 75))


def grid_lines(frame):
    # Median profiles suppress isolated traces and cursor marks.
    green = frame[..., 1]
    x_profile = np.median(green[22:119, :], axis=0)
    y_profile = np.median(green[:, 12:173], axis=1)
    lines = []
    for profile, guesses in ((x_profile, (43, 92, 141, 190)),
                             (y_profile, (18, 67, 116))):
        for center in guesses:
            lo, hi = center - 5, center + 6
            idx = lo + int(np.argmin(profile[lo:hi]))
            shoulder = float(np.median(profile[lo:hi]))
            lines.append(None if idx in (lo, hi - 1) or shoulder - profile[idx] < 5
                         else idx * 2)
    return lines


def blue_stats(frames):
    # Use a 120 x 71 subsample as a fast screen-content diagnostic.
    _, blue = color_masks(frames[:, ::2, ::2])
    _, height, width = blue.shape
    x0, y0, x1, y1 = pixel_box(ROI["regions"]["battery"], width, height)
    battery = blue[:, y0:y1, x0:x1]
    runs = np.zeros(battery.shape[1:], dtype=np.int32)
    longest = 0
    example = None
    for frame_index, frame in enumerate(battery):
        runs = (runs + 1) * frame
        current = int(runs.max())
        if current > longest:
            longest = current
            y, x = np.unravel_index(runs.argmax(), runs.shape)
            example = {
                "preview_x_y": [int(x) + x0, int(y) + y0],
                "first_frame_zero_based": frame_index + 1 - longest,
                "last_frame_zero_based": frame_index,
            }
    return {
        "battery_region_blue_pixels_resolution": [blue.shape[2], blue.shape[1]],
        "battery_region_blue_fraction_median": round(float(np.median(battery.mean(axis=(1, 2)))), 6),
        "battery_region_blue_fraction_peak": round(float(battery.mean(axis=(1, 2)).max()), 6),
        "battery_region_longest_same_pixel_blue_run_frames": longest,
        "battery_region_longest_run_example": example,
    }


def inspect(path, root):
    rel = path.relative_to(root).as_posix()
    group = "/".join(rel.split("/")[:-1])
    name_clock = re.fullmatch(r"(\d{8})_(\d{6})_p", path.stem)
    metadata = probe(path)
    stream = metadata["streams"][0]
    packets = metadata["packets"]
    pts = [int(p["pts"]) for p in packets]
    packet_duration = [int(p["duration"]) for p in packets]
    delta = np.diff(pts)
    frames = decode(path, SIZE)
    if len(frames) != len(pts) or len(frames) != int(stream["nb_frames"]):
        raise ValueError(f"Frame count mismatch for {path}")
    samples = np.linspace(0, len(frames) - 1, 5, dtype=int)
    grid = [grid_lines(frames[i]) for i in samples]
    columns = [[v for v in line if v is not None] for line in zip(*grid)]
    spans = [max(c) - min(c) for c in columns if len(c) >= 3]
    time_base = Fraction(stream["time_base"])
    fps = float(Fraction(stream["avg_frame_rate"]))
    row = {
        "video_path": rel,
        "trial_id": rel.removesuffix(".mp4"),
        "ground_truth": group.split("/")[0] if group in GROUPS else None,
        "specimen_type": group.split("/")[-1] if "/" in group and group in GROUPS else None,
        "filename_clock": "_".join(name_clock.groups()) if name_clock else None,
        "filename_clock_status": "acquisition order only; wall clock unverified",
        "recording_session_id": None,
        "condition_id": None,
        "trial_clip_interval_seconds": [0.0, float(stream["duration"])],
        "physical_event_onset_seconds": None,
        "format": "MP4",
        "codec": stream["codec_name"],
        "pixel_format": stream["pix_fmt"],
        "resolution": [stream["width"], stream["height"]],
        "avg_frame_rate_fraction": stream["avg_frame_rate"],
        "fps": fps,
        "duration_seconds": float(metadata["format"]["duration"]),
        "decoded_frames": len(frames),
        "pts_time_base": str(time_base),
        "first_packet_pts": pts[0],
        "packet_pts_step_ticks": sorted(set(delta.tolist())),
        "packet_duration_ticks": sorted(set(packet_duration)),
        "container_creation_time": metadata["format"].get("tags", {}).get("creation_time"),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "grid_sample_frame_indices": samples.tolist(),
        "grid_x_then_y_pixels": grid,
        "grid_median_x_then_y_pixels": [float(np.median(c)) if len(c) >= 3 else None for c in columns],
        "grid_max_within_clip_span_pixels": max(spans, default=None),
        "grid_reliable_lines": len(spans),
        "identical_adjacent_preview_frames": int(np.all(frames[1:] == frames[:-1], axis=(1, 2, 3)).sum()),
        **blue_stats(frames),
    }
    return row


def make_previews(rows, root, out):
    # A deterministic sample across object types in the large acquisition batches.
    (out / "frames").mkdir(exist_ok=True)
    sheet = Image.new("RGB", (1220, 7 * 177 + 28), (23, 31, 45))
    contact = ImageDraw.Draw(sheet)
    contact.text((10, 8), "Original frames | one clip per directory group | times are relative to clip start", fill="white")
    roi_sheet = Image.new("RGB", (1456, 7 * 309 + 28), (23, 31, 45))
    overlay = ImageDraw.Draw(roi_sheet)
    overlay.text((10, 8), "Original frame | Proposed ROIs: Coin (red), Gap (yellow), Battery (blue), Valid plot (green) | Trial color mask: red / cyan-blue", fill="white")
    frame_index = []
    for row_index, group in enumerate(sorted(GROUPS)):
        eligible = sorted((r for r in rows if r["video_path"].startswith(group + "/")),
                          key=lambda r: r["video_path"])
        row = eligible[len(eligible) // 2]
        frames = decode(root / row["video_path"], tuple(row["resolution"]))
        w, h = row["resolution"]
        assert len(frames) == row["decoded_frames"]
        step = row["packet_pts_step_ticks"][0] * float(Fraction(row["pts_time_base"]))
        assert len(row["packet_pts_step_ticks"]) == 1
        for column, requested in enumerate(PREVIEW_TIMES):
            idx = min(round(requested / step), len(frames) - 1)
            t = idx * step
            rgb = frames[idx]
            original = Image.fromarray(rgb)
            x, y = 10 + column * 242, 28 + row_index * 177
            title = f"{group} | {t:.2f} s"
            contact.text((x, y), title, fill="white")
            sheet.paste(original.resize(SIZE, Image.Resampling.LANCZOS), (x, y + 19))
            filename = f"{group.replace('/', '_')}_{Path(row['video_path']).stem}_f{idx:03d}.png"
            original.save(out / "frames" / filename)
            frame_index.append({"file": f"frames/{filename}", "source_video": row["video_path"],
                                "frame_index_zero_based": idx, "clip_seconds": round(t, 6)})
            if column != 2:
                continue
            marked = original.copy()
            draw = ImageDraw.Draw(marked)
            colors = {"valid_plot": "#1fa854", "coin": "#e43137",
                      "gap": "#e8a100", "battery": "#195bdd"}
            for label, region in ROI["regions"].items():
                x0, y0, x1, y1 = pixel_box(region, w, h)
                draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=colors[label], width=2)
            red, blue = color_masks(rgb)
            mask = np.full_like(rgb, 28)
            mask[red] = (245, 55, 70)
            mask[blue] = (36, 195, 246)
            y = 28 + row_index * 309
            overlay.text((8, y), f"{title} | {Path(row['video_path']).name} | frame {idx}", fill="white")
            for col, panel in enumerate((original, marked, Image.fromarray(mask))):
                roi_sheet.paste(panel, (8 + col * 482, y + 18))
    sheet.save(out / "representative_frames.png")
    roi_sheet.save(out / "roi_color_review.png")
    (out / "frame_index.json").write_text(json.dumps(frame_index, indent=2) + "\n", encoding="utf-8")


def make_quality_examples(rows, root, out):
    count_field = "battery_region_longest_same_pixel_blue_run_frames"
    groups = ("Battery", "Coin", "Empty")
    examples = [max((r for r in rows if r["ground_truth"] == label), key=lambda r: r[count_field])
                for label in groups]
    geometry = max(rows, key=lambda r: r["grid_max_within_clip_span_pixels"])
    sheet = Image.new("RGB", (1220, 4 * 184 + 30), (23, 31, 45))
    draw = ImageDraw.Draw(sheet)
    draw.text((10, 8), "Quality review | White circles track one fixed blue-mask location | Final row shows the largest sampled grid span", fill="white")
    for i, row in enumerate(examples + [geometry]):
        run = row["battery_region_longest_run_example"]
        if i < len(examples):
            lo, hi = run["first_frame_zero_based"], run["last_frame_zero_based"]
            indices = np.linspace(lo, hi, 5, dtype=int)
            xy = tuple(v * 2 for v in run["preview_x_y"])
            note = f"{row[count_field]} consecutive mask-positive frames at the marked location"
        else:
            indices = row["grid_sample_frame_indices"]
            xy = None
            note = f"Maximum grid span: {row['grid_max_within_clip_span_pixels']} source pixels"
        frames = decode(root / row["video_path"], SIZE)
        y = 30 + i * 184
        draw.text((10, y), f"{row['video_path']} | {note}", fill="white")
        for j, idx in enumerate(indices):
            x = 10 + j * 242
            frame = Image.fromarray(frames[idx])
            if xy is not None:
                fx, fy = xy
                ImageDraw.Draw(frame).ellipse((fx - 8, fy - 8, fx + 8, fy + 8),
                                             outline="white", width=2)
            draw.text((x, y + 18), f"Frame {idx}", fill="white")
            sheet.paste(frame, (x, y + 34))
    sheet.save(out / "quality_examples.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    out = HERE / "output"
    videos = sorted(args.root.rglob("*.mp4"))
    if not videos:
        parser.error(f"No MP4 files found in {args.root}")
    out.mkdir(exist_ok=True)
    assert pixel_box([0, 0, 1, 1], 480, 284) == (0, 0, 480, 284)
    assert [m.tolist() for m in color_masks(np.array([[255, 0, 0], [0, 150, 255], [200, 200, 200]]))] == [
        [True, False, False], [False, True, False]]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = []
        for row in pool.map(lambda path: inspect(path, args.root), videos):
            rows.append(row)
            if len(rows) % 100 == 0:
                print(f"Inspected {len(rows)} / {len(videos)} clips", flush=True)
    path = out / "video_manifest.json"
    path.write_text(json.dumps({"data_root": args.root.as_posix(), "videos": rows}, indent=2) + "\n",
                    encoding="utf-8")
    print("Clips by ground truth:", dict(Counter(r["ground_truth"] for r in rows)), flush=True)
    make_previews(rows, args.root, out)
    make_quality_examples(rows, args.root, out)
    print(f"Saved diagnostics to {out}", flush=True)


if __name__ == "__main__":
    main()
