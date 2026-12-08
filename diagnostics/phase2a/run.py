"""Development-only diagnostics for rendered detector traces."""

from collections import defaultdict
import csv
from fractions import Fraction
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from inspect_dataset import GROUPS, ROI, color_masks, decode, pixel_box

ROOT = OUT.parent.parent
CFG = json.loads((OUT / "settings.json").read_text(encoding="utf-8"))
W, H = 480, 284
Y, X = np.ogrid[:H, :W]
BOX = {name: pixel_box(bounds, W, H) for name, bounds in ROI["regions"].items()}
METHODS = ("None", "Mean excess", "Median excess", "Static mask", "Spatial weight")
FEATURES = ("Coin warm", "Battery cool", "Gap cool", "Edge cool", "Full plot cool")
ACCENT = ("#e45e52", "#3278c5", "#9b6617", "#117b75", "#7a58ae")


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def save_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def choose_clips(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["ground_truth"] and row["filename_clock"]:
            group = row["video_path"].rsplit("/", 1)[0]
            grouped[group][row["filename_clock"][:8]].append(row)
    selections = []
    plan = CFG["selection"]
    for group in sorted(GROUPS):
        buckets = grouped[group]
        for date, clips in sorted(buckets.items()):
            clips.sort(key=lambda clip: clip["filename_clock"])
            if group == "Empty":
                roles = (("empty_fit", plan["empty_fit_offsets_per_prefix"]),
                         ("empty_check", plan["empty_check_offsets_per_prefix"]))
            elif date == max(buckets, key=lambda d: len(buckets[d])):
                roles = (("object_check", plan["object_offsets_in_largest_filename_prefix"]),)
            else:
                continue
            for role, offsets in roles:
                for offset in offsets:
                    selections.append({**clips[offset], "development_role": role})
    assert len({clip["video_path"] for clip in selections}) == len(selections)
    return selections


def rect(box):
    x0, y0, x1, y1 = box
    return (X >= x0) & (X < x1) & (Y >= y0) & (Y < y1)


def inset(box, width):
    x0, y0, x1, y1 = box
    return (x0 + width, y0 + width, x1 - width, y1 - width)


def spatial_masks():
    valid_box = BOX["valid_plot"]
    x0, y0, x1, y1 = BOX["battery"]
    battery_boxes = {
        "Current": (x0, y0, x1, y1),
        "Extended left": (round(W * CFG["roi"]["battery_left_extension_normalized"]), y0, x1, y1),
        "Full bottom": (valid_box[0], y0, valid_box[2], y1),
    }
    valid = rect(valid_box)
    interior = {p: rect(inset(valid_box, p)) for p in CFG["roi"]["edge_width_pixels"]}
    return valid, interior, battery_boxes


def hsv_evidence(rgb, settings=None):
    settings = CFG["hsv"] if settings is None else settings
    hsv = np.stack([np.asarray(Image.fromarray(frame).convert("HSV")) for frame in rgb])
    hue, saturation, value = (hsv[..., i] for i in range(3))
    degrees = hue.astype(np.float32) * (360 / 255)
    adequate_value = value >= round(255 * settings["min_value"])
    adequate_saturation = saturation >= round(255 * settings["binary_min_saturation"])
    chroma = ((saturation.astype(np.uint16) * value + 127) // 255).astype(np.uint8)
    evidence = []
    for color in ("warm", "cool"):
        hue_gate = np.zeros(hue.shape, dtype=bool)
        for lo, hi in settings[f"{color}_degrees"]:
            hue_gate |= (degrees >= lo) & (degrees <= hi)
        eligible = hue_gate & adequate_value
        evidence.extend((eligible & adequate_saturation, chroma * eligible))
    return evidence


def average_in_region(values, mask, scale=1):
    assert mask.any()
    return np.mean(values[:, mask], axis=1, dtype=np.float64) / scale


def fit_background(clips, data_root):
    rgb_samples, cool_samples, warm_occupancy, cool_occupancy = [], [], [], []
    for clip in clips:
        frames = decode(data_root / clip["video_path"], (W, H))[::CFG["selection"]["fit_frame_stride"]].copy()
        warm, _, cool, cool_score = hsv_evidence(frames)
        rgb_samples.append(frames)
        cool_samples.append(cool_score)
        warm_occupancy.append(warm.mean(axis=0))
        cool_occupancy.append(cool.mean(axis=0))
    rgb = np.concatenate(rgb_samples)
    score = np.concatenate(cool_samples)
    occupancy = np.stack(cool_occupancy)
    params = CFG["background"]
    recurrence = (occupancy >= params["static_cool_threshold_within_trial_fraction"]).mean(axis=0)
    return {
        "mean_rgb": np.rint(rgb.mean(axis=0)).astype(np.uint8),
        "median_rgb": np.median(rgb, axis=0).astype(np.uint8),
        "warm_occupancy": np.mean(warm_occupancy, axis=0),
        "cool_occupancy": occupancy.mean(axis=0),
        "cool_recurrence": recurrence,
        "cool_mean": score.mean(axis=0, dtype=np.float32),
        "cool_median": np.median(score, axis=0).astype(np.float32),
        "static_mask": recurrence >= params["static_cool_threshold_trial_fraction"],
        "fit_frames": len(rgb),
    }


def suppress(score, background):
    score = score.astype(np.float32)
    weight = np.maximum(CFG["background"]["weight_floor"], 1 - background["cool_occupancy"])
    return (score,
            np.maximum(score - background["cool_mean"], 0),
            np.maximum(score - background["cool_median"], 0),
            score * ~background["static_mask"],
            score * weight.astype(np.float32))


def cursor_candidates(rgb):
    """Screen for dark rings on a coarse lattice. Centers are unverified candidates."""
    gray = rgb.astype(np.uint16).sum(axis=-1)
    dark = gray < 390
    sy, sx = np.mgrid[24:H-24:3, 24:W-24:3]
    best = np.zeros(sx.shape, dtype=np.int16)
    best_radius = np.zeros(sx.shape, dtype=np.int16)
    for radius in (15, 18, 21):
        hits = []
        for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            dx, dy = round(radius * np.cos(angle)), round(radius * np.sin(angle))
            hits.append(dark[sy + dy, sx + dx])
        quadrants = np.asarray(hits).reshape(4, 4, *sx.shape).sum(axis=1)
        ring = quadrants.sum(axis=0)
        ring[(quadrants.min(axis=0) < 1) | dark[sy, sx]] = 0
        improve = ring > best
        best[improve], best_radius[improve] = ring[improve], radius
    candidates = []
    for i in np.argsort(best.ravel())[::-1]:
        yy, xx = np.unravel_index(i, best.shape)
        if best[yy, xx] < 8 or len(candidates) == 3:
            break
        x, y = int(sx[yy, xx]), int(sy[yy, xx])
        if all((x - a)**2 + (y - b)**2 > 30**2 for a, b, _ in candidates):
            candidates.append([x, y, int(best_radius[yy, xx])])
    dark_nearby = np.pad(dark, 2)
    dark_nearby = np.logical_or.reduce(
        [dark_nearby[dy:dy + H, dx:dx + W] for dx in range(5) for dy in range(5)])
    fringe = np.zeros((H, W), dtype=bool)
    for x, y, radius in candidates:
        distance_sq = (X - x)**2 + (Y - y)**2
        fringe |= (distance_sq >= (radius - 4)**2) & (distance_sq <= (radius + 4)**2)
    return candidates, fringe & dark_nearby & (gray < 620)


def color_overlay(rgb, warm, cool):
    pixels = rgb.copy()
    pixels[warm] = (236, 79, 38)
    pixels[cool] = (20, 178, 241)
    return Image.fromarray(pixels)


def heat(values, color=(35, 180, 235), vmax=1):
    weight = np.clip(values / vmax, 0, 1)[..., None]
    pixels = np.asarray((23, 29, 42)) * (1 - weight) + np.asarray(color) * weight
    return Image.fromarray(np.rint(pixels).astype(np.uint8))


def panel_grid(name, title, columns, rows):
    step = 331
    canvas = Image.new("RGB", (20 + len(columns) * step, 74 + len(rows) * 221), "#f3f6fa")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), title, fill="#172a41", font=font(21))
    for col, label in enumerate(columns):
        draw.text((10 + step * col, 43), label, fill="#172a41", font=font(15))
    for index, (note, images) in enumerate(rows):
        y = 69 + 221 * index
        draw.text((10, y), note, fill="#34465b", font=font(14))
        for col, image in enumerate(images):
            canvas.paste(image.resize((320, 189), Image.Resampling.LANCZOS), (10 + step * col, y + 21))
    canvas.save(OUT / name)


def write_background_panels(background, fit_count, edge):
    panel_grid("empty_background.png", "Empty fit scans | RGB reference images and occupancy",
               ("Mean RGB", "Median RGB", "Warm occupancy", "Cool occupancy", "Edge cool occupancy"),
               [(f"{fit_count} Empty fit trials, {background['fit_frames']} sampled frames. Occupancy: dark = 0%, luminous = 100%.",
                 [Image.fromarray(background[key]) for key in ("mean_rgb", "median_rgb")] + [
                   heat(background["warm_occupancy"], (252, 153, 72)),
                   heat(background["cool_occupancy"]), heat(background["cool_occupancy"] * edge)])])
    panel_grid("empty_recurrence.png", "Empty fit scans | spatial recurrence and background candidates",
               ("Warm edge occupancy", "Cool trial recurrence", "Static mask", "Spatial weight reduction"),
               [("Recurrence is the share of fit trials with at least 25% cool occupancy at a pixel. Map scale: 0-100%.",
                 [heat(background["warm_occupancy"] * edge, (252, 153, 72)),
                  heat(background["cool_recurrence"]), heat(background["static_mask"]),
                  heat(np.minimum(1 - CFG["background"]["weight_floor"], background["cool_occupancy"]))])])


def temporal_plot(examples, filename="temporal_features.png", heading="Battery, Coin and Empty development examples"):
    canvas = Image.new("RGB", (1260, 870), "#f3f6fa")
    d = ImageDraw.Draw(canvas)
    d.text((22, 13), f"Raw temporal features | {heading}", fill="#182941", font=font(24))
    d.text((22, 48), "Left: HSV-positive pixel area. Right: hue-gated chroma score. Both normalized by ROI area.", fill="#34465b", font=font(16))
    for i, (video, t, trace) in enumerate(examples):
        top = 100 + i * 242
        d.text((22, top), video, fill="#172a41", font=font(18))
        for definition in range(2):
            left = 65 + definition * 606
            x0, y0, width, height = left, top + 27, 550, 165
            scale = max(0.01, max(float(r[definition].max()) for _, _, r in examples) * 1.05)
            for tick in np.linspace(0, 1, 5):
                yy = y0 + height * (1 - tick)
                d.line((x0, yy, x0 + width, yy), fill="#d1d8e0")
                d.text((x0 - 6, yy), f"{tick * scale * 100:.1f}", fill="#34465b", anchor="rm", font=font(13))
            for color, line in zip(ACCENT, trace[definition]):
                coords = list(zip(x0 + width * t / 10, y0 + height * (1 - line / scale)))
                d.line(coords, fill=color, width=2)
            for seconds in range(0, 11, 2):
                d.text((x0 + seconds * width / 10, y0 + height + 7), str(seconds), fill="#34465b", anchor="mt", font=font(13))
            d.text((x0 + width / 2, y0 + height + 24), "Time from clip start (s)", fill="#34465b", anchor="mt", font=font(13))
            d.text((x0 + width, y0 - 9), "Area (%)" if definition == 0 else "Chroma score (% of full scale)",
                   fill="#34465b", anchor="rb", font=font(12))
    for i, (name, color) in enumerate(zip(FEATURES, ACCENT)):
        x = 65 + i * 230
        d.line((x, 841, x + 21, 841), fill=color, width=3)
        d.text((x + 26, 832), name, fill="#172a41", font=font(14))
    canvas.save(OUT / filename)


def write_class_temporal_panels():
    records = defaultdict(list)
    with (OUT / "temporal_features.csv").open(encoding="utf-8", newline="") as file:
        for row in list(csv.reader(file))[1:]:
            records[row[0]].append([float(v) for v in [row[4], *row[10:]]])
    for label in ("Battery", "Coin", "Empty"):
        paths = [path for path in records if path.split("/")[0] == label]
        if label == "Empty":
            selected = [paths[i] for i in np.linspace(0, len(paths) - 1, 3, dtype=int)]
        else:
            first_by_type = {}
            for path in paths:
                first_by_type.setdefault(path.split("/")[1], path)
            selected = list(first_by_type.values())
        panels = []
        for path in selected:
            values = np.asarray(records[path]).T
            panels.append((path, values[0], values[1:].reshape(2, 5, -1)))
        temporal_plot(panels, f"temporal_{label.lower()}.png", f"{label} development examples")


def roi_comparison(rgb, battery_boxes, interior, valid):
    images = []
    for box in battery_boxes.values():
        image = Image.fromarray(rgb.copy())
        d = ImageDraw.Draw(image)
        for name, color in (("coin", "#ef5849"), ("gap", "#e9ac19")):
            d.rectangle(BOX[name], outline=color, width=2)
        d.rectangle(box, outline="#1357d4", width=2)
        images.append(image)
    mask = rgb.copy()
    for width, color in ((8, (161, 100, 214)), (4, (252, 172, 50)), (2, (31, 183, 182))):
        mask[valid & ~interior[width]] = color
    images.append(Image.fromarray(mask))
    return images


def summarize_roi(cool, score, valid, interior, boxes):
    output = {}
    for name, box in boxes.items():
        mask = rect(box) & valid
        area = average_in_region(cool, mask)
        intensity = average_in_region(score, mask, 255)
        erosion = {}
        for width, retained in interior.items():
            trimmed = mask & retained
            erosion[str(width)] = {
                "area_mae_pp": float(np.abs(area - average_in_region(cool, trimmed)).mean() * 100),
                "score_mae_pp": float(np.abs(intensity - average_in_region(score, trimmed, 255)).mean() * 100),
                "cool_evidence_mass_retained": float(score[:, trimmed].sum() / max(1, score[:, mask].sum())),
            }
        shifts = {}
        for p in CFG["roi"]["shift_pixels"]:
            differences_area, differences_score = [], []
            for dx, dy in ((-p, 0), (p, 0), (0, -p), (0, p)):
                moved = rect(tuple(v + (dx if i % 2 == 0 else dy) for i, v in enumerate(box))) & valid
                differences_area.append(np.abs(area - average_in_region(cool, moved)).mean() * 100)
                differences_score.append(np.abs(intensity - average_in_region(score, moved, 255)).mean() * 100)
            shifts[str(p)] = {"worst_area_mae_pp": float(max(differences_area)),
                              "worst_score_mae_pp": float(max(differences_score))}
        output[name] = {"pixels": int(mask.sum()), "area_mean_pp": float(area.mean() * 100),
                        "score_mean_pp": float(intensity.mean() * 100),
                        "evidence_mass": int(score[:, mask].sum()),
                        "shifts": shifts, "edge_exclusions": erosion}
    return output


def inspect_cursors(frames, cool, rgb_cool, scores, t):
    observed = []
    movements = []
    removed = [0, 0, 0]
    total = [0, 0, 0]
    previous = []
    for i in range(0, len(frames), 4):
        centers, fringe = cursor_candidates(frames[i])
        observed.append({"frame_index": i, "time_seconds": float(t[i]), "centers_x_y_radius": centers})
        matches = sorted((float(np.hypot(x - a, y - b)), j, k)
                         for j, (x, y, _) in enumerate(centers)
                         for k, (a, b, _) in enumerate(previous))
        used_j, used_k = set(), set()
        for distance, j, k in matches:
            if distance <= 60 and j not in used_j and k not in used_k:
                movements.append(distance)
                used_j.add(j)
                used_k.add(k)
        previous = centers
        for index, evidence in enumerate((rgb_cool[i], cool[i], scores[i])):
            removed[index] += int(evidence[fringe].sum())
            total[index] += int(evidence.sum())
    return {"observations": observed,
            "moving_match_count": sum(d >= 3 for d in movements),
            "matched_candidate_pairs": len(movements),
            "match_displacements_px": movements,
            "candidate_positive_frames": sum(bool(o["centers_x_y_radius"]) for o in observed),
            "cool_evidence_intersecting_fringe_fraction": {
                name: a / max(1, b) for name, a, b in zip(("RGB", "HSV", "Chroma"), removed, total)}}


def main():
    manifest = json.loads((OUT.parent / "output" / "video_manifest.json").read_text(encoding="utf-8"))
    data_root = ROOT / manifest["data_root"]
    clips = choose_clips(manifest["videos"])
    fit_clips = [c for c in clips if c["development_role"] == "empty_fit"]
    check_clips = [c for c in clips if c["development_role"] != "empty_fit"]
    save_json("development_clips.json", [{
        key: clip[key] for key in ("video_path", "sha256", "ground_truth", "development_role")
    } for clip in clips])
    print(f"Development only: {len(fit_clips)} Empty fit clips, {len(check_clips)} check clips", flush=True)
    valid, interior, boxes = spatial_masks()
    edge = valid & ~interior[max(interior)]
    region_masks = (rect(BOX["coin"]) & valid, rect(boxes["Extended left"]) & valid,
                    rect(BOX["gap"]) & valid, edge, valid)
    assert all(m.any() for m in region_masks) and np.all(~edge | valid)
    assert not np.any(rect(BOX["coin"]) & rect(BOX["gap"]))
    assert not np.any(rect(boxes["Extended left"]) & rect(BOX["gap"]))
    test = np.array([[[[255, 0, 0], [255, 170, 0], [200, 200, 200], [0, 180, 255]]]], dtype=np.uint8)
    assert hsv_evidence(test)[0].ravel().tolist() == [True, True, False, False]
    assert hsv_evidence(test)[2].ravel().tolist() == [False, False, False, True]
    background = fit_background(fit_clips, data_root)
    np.savez_compressed(OUT / "empty_background_model.npz", **background, edge_mask=edge)
    write_background_panels(background, len(fit_clips), edge)
    plot_examples, seg_examples, roi_examples, bg_examples, cursor_examples, summaries = [], [], [], [], [], []
    examples = {}
    for selected in check_clips:
        examples.setdefault(selected["ground_truth"], selected["video_path"])
    # Inspect one early development clip per specimen for the spatial panels.
    group_examples = {}
    for selected in check_clips:
        group_examples.setdefault(selected["video_path"].rsplit("/", 1)[0], selected["video_path"])
    columns = ["video_path", "ground_truth", "development_role", "frame_index", "clip_time_seconds"]
    keys = ("coin_warm", "battery_cool", "gap_cool", "edge_cool", "full_plot_cool")
    with (OUT / "temporal_features.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns + [f"{key}_{definition}" for definition in ("rgb_area_fraction", "hsv_area_fraction", "chroma_0_to_1") for key in keys])
        for clip in check_clips:
            path = clip["video_path"]
            label = clip["ground_truth"]
            frames = decode(data_root / path, (W, H))
            assert len(frames) == clip["decoded_frames"]
            assert len(clip["packet_pts_step_ticks"]) == 1
            interval = float(clip["packet_pts_step_ticks"][0] * Fraction(clip["pts_time_base"]))
            t = np.arange(len(frames)) * interval
            rw, rc = color_masks(frames)
            warm, ws, cool, cs = hsv_evidence(frames)
            series = [np.stack([average_in_region(w if i == 0 else c, mask, scale)
                                for i, mask in enumerate(region_masks)])
                      for w, c, scale in ((rw, rc, 1), (warm, cool, 1), (ws, cs, 255))]
            concatenated = np.concatenate(series, axis=0)
            assert np.isfinite(concatenated).all() and 0 <= concatenated.min() <= concatenated.max() <= 1
            for i, (ti, values) in enumerate(zip(t, concatenated.T)):
                writer.writerow([path, label, clip["development_role"], i, f"{ti:.6f}",
                                 *(f"{value:.8f}" for value in values)])
            configs = summarize_roi(cool, cs, valid, interior, boxes)
            cursor = inspect_cursors(frames, cool, rc, cs, t)
            background_means = {}
            # Avoid holding multiple full-resolution float video arrays in memory.
            for mode in METHODS:
                background_means[mode] = []
            masks = region_masks[1:]
            for start in range(0, len(cs), 20):
                for mode, processed in zip(METHODS, suppress(cs[start:start + 20], background)):
                    background_means[mode].append([average_in_region(processed, mask, 255).sum() for mask in masks])
            bg_means = {mode: (np.sum(values, axis=0) * 100 / len(cs)).tolist()
                        for mode, values in background_means.items()}
            summaries.append({"video_path": path, "ground_truth": label,
                              "mean_roi_features_percent": (concatenated.mean(axis=1) * 100).tolist(),
                              "battery_configs": configs, "crosshair": cursor,
                              "background_mean_chroma_percent": bg_means})
            if path in group_examples.values():
                index = int(np.argmin(np.abs(t - 4.5)))
                rgb = frames[index]
                note = f"{path} | {t[index]:.2f} s | frame {index}"
                seg_examples.append((note, [Image.fromarray(rgb), color_overlay(rgb, rw[index], rc[index]),
                                             color_overlay(rgb, warm[index], cool[index]),
                                             heat(ws[index] / 255, (245, 139, 50), vmax=0.35),
                                             heat(cs[index] / 255, vmax=0.35)]))
                roi_examples.append((note, roi_comparison(rgb, boxes, interior, valid)))
            if path in examples.values():
                plot_examples.append((path, t, series[1:]))
                index = int(np.argmin(np.abs(t - 4.5)))
                rgb = frames[index]
                note = f"{path} | {t[index]:.2f} s | frame {index}"
                bg_examples.append((note, [Image.fromarray(rgb)] +
                                    [heat(value / 255, vmax=0.35) for value in suppress(cs[index], background)]))
                # Spread examples over time and include only candidate-positive frames when available.
                positives = [o["frame_index"] for o in cursor["observations"] if o["centers_x_y_radius"]]
                for moment in (1.0, 5.5):
                    index = min(positives or [0], key=lambda i: abs(t[i] - moment))
                    rgb = frames[index]
                    centers, fringe = cursor_candidates(rgb)
                    marked = Image.fromarray(rgb.copy())
                    marker = ImageDraw.Draw(marked)
                    for x, y, radius in centers:
                        marker.ellipse((x-radius, y-radius, x+radius, y+radius), outline="#e53e3e", width=2)
                    cursor_examples.append((f"{path} | {t[index]:.2f} s | frame {index}",
                                            [Image.fromarray(rgb), marked,
                                             color_overlay(rgb, warm[index], cool[index]),
                                             color_overlay(rgb, warm[index], cool[index] & ~fringe)]))
            print(f"Checked {len(summaries)} / {len(check_clips)}: {path}", flush=True)
    save_json("diagnostic_metrics.json", {
        "feature_order": list(FEATURES), "background_feature_order": list(FEATURES[1:]),
        "empty_fit_frames": background["fit_frames"], "static_mask_pixels": int(background["static_mask"].sum()),
        "edge_mean_cool_occupancy": float(background["cool_occupancy"][edge].mean()),
        "interior_mean_cool_occupancy": float(background["cool_occupancy"][interior[max(interior)]].mean()),
        "battery_boxes_xyxy_pixels": boxes, "clips": summaries,
    })
    panel_grid("color_segmentation.png", "Color masks | development frames",
               ("Original frame", "RGB overlay", "HSV overlay", "Warm chroma (0-0.35)", "Cool chroma (0-0.35)"),
               seg_examples)
    panel_grid("roi_configurations.png", "ROI configurations | bottom band and edge sensitivity",
               ("Current Battery", "Extended left Battery", "Full bottom Battery", "Edge strips: 2 / 4 / 8 px"), roi_examples)
    panel_grid("background_comparison.png", "Empty-derived background suppression | cool chroma on a common scale",
               ("Original frame", *METHODS), bg_examples)
    panel_grid("crosshair_review.png", "Crosshair candidates | limited fringe suppression",
               ("Original frame", "Dark-ring candidates", "HSV overlay before", "HSV overlay after trial rule"), cursor_examples)
    temporal_plot(plot_examples)
    write_class_temporal_panels()


if __name__ == "__main__":
    main()
