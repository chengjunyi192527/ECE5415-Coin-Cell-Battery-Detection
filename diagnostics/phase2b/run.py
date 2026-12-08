"""Freeze whole-trial development/test blocks and export screen-video features."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np

from diagnostics.phase2a.run import hsv_evidence
from diagnostics.inspect_dataset import decode, pixel_box, ROI

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "Data" / "processed"
MANIFEST = ROOT / "diagnostics" / "output" / "video_manifest.json"
SPLIT = OUT / "dataset_split.csv"
CONFIG = OUT / "feature_config.json"
KEYS = ("coin_warm", "battery_cool", "gap_cool", "edge_cool", "full_plot_cool")
COLUMNS = ("video_id", "frame_index", "timestamp_seconds", "split",
           *(f"{key}_{measure}" for key in KEYS for measure in ("area", "chroma")))
EARLY_VISUAL = (
    "Battery/CR1620/20250410_165604_p.mp4",
    "Battery/CR1632/20250410_155911_p.mp4",
    "Battery/CR2032/20250410_151710_p.mp4",
    "Coin/Nickel/20250409_215001_p.mp4",
    "Coin/Penny/20250409_224548_p.mp4",
    "Coin/Quarter/20250409_232818_p.mp4",
    "Empty/20250409_205000_p.mp4",
)


def load_inputs():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    source = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rows = source["videos"]
    paths = [row["video_path"] for row in rows]
    assert len(paths) == len(set(paths)) == 804
    assert len({row["sha256"] for row in rows}) == 804
    assert all(row["ground_truth"] and row["filename_clock"] for row in rows)
    actual = {p.relative_to(ROOT / cfg["raw_root"]).as_posix()
              for p in (ROOT / cfg["raw_root"]).rglob("*.mp4")}
    assert actual == set(paths), "The input videos no longer match the Phase 1 manifest."
    return cfg, rows


def split_reasons(rows):
    reviewed = defaultdict(set)
    for path in EARLY_VISUAL:
        reviewed[path].add("early_phase1_visual")
    for item in json.loads((MANIFEST.parent / "frame_index.json").read_text(encoding="utf-8")):
        reviewed[item["source_video"]].add("phase1_contact_sheet")
    run_key = "battery_region_longest_same_pixel_blue_run_frames"
    for label in ("Battery", "Coin", "Empty"):
        matching = [r for r in rows if r["ground_truth"] == label]
        longest = max(r[run_key] for r in matching)
        for row in matching:
            if row[run_key] == longest:
                reviewed[row["video_path"]].add("phase1_persistence_maximum")
    geometry = max(rows, key=lambda r: r["grid_max_within_clip_span_pixels"])
    reviewed[geometry["video_path"]].add("phase1_geometry_visual")
    phase2a = json.loads((HERE.parent / "phase2a" / "development_clips.json").read_text(encoding="utf-8"))
    assert len(phase2a) == 38
    for clip in phase2a:
        reviewed[clip["video_path"]].add(f"phase2a_{clip['development_role']}")
    assert set(reviewed) <= {r["video_path"] for r in rows}
    return reviewed


def freeze_split(cfg, rows):
    if SPLIT.exists():
        raise ValueError("A frozen split exists; use extract with the existing split.")
    policy = cfg["split_policy"]
    reserved = split_reasons(rows)
    cohorts = defaultdict(list)
    for row in rows:
        cohorts[row["video_path"].rsplit("/", 1)[0]].append(row)
    assignments = []
    for cohort, videos in sorted(cohorts.items()):
        recordings = []
        previous = None
        counts = Counter(v["filename_clock"][:8] for v in videos)
        dominant = counts.most_common(1)[0][0]
        for video in sorted(videos, key=lambda v: v["filename_clock"]):
            when = datetime.strptime(video["filename_clock"], "%Y%m%d_%H%M%S")
            if previous is None or (when - previous).total_seconds() > policy["inferred_group_gap_seconds"]:
                recordings.append([])
            recordings[-1].append(video)
            previous = when
        blocks = []
        has_clean_natural_group = any(
            policy["minimum_test_block_trials"] <= len(g) <= policy["long_group_over_trials"]
            and g[0]["filename_clock"][:8] == dominant
            and not any(v["video_path"] in reserved for v in g)
            for g in recordings
        )
        for group_index, group in enumerate(recordings, 1):
            size = policy["long_group_block_trials"]
            group_id = f"{cohort.replace('/', '-')}-g{group_index:02d}"
            chunks = [group]
            if (len(group) > policy["long_group_over_trials"]
                    or (not has_clean_natural_group and len(group) >= 2 * size)):
                chunks = [group[i:i+size] for i in range(0, len(group), size)]
                if len(chunks[-1]) < policy["minimum_test_block_trials"]:
                    chunks[-2].extend(chunks.pop())
            for block_index, batch in enumerate(chunks, 1):
                blocks.append((group_id, f"{group_id}-b{block_index:02d}", batch))
        eligible = [block for block in blocks if len(block[2]) >= policy["minimum_test_block_trials"]
                    and block[2][0]["filename_clock"][:8] == dominant
                    and not any(v["video_path"] in reserved for v in block[2])]
        if eligible:
            chosen = eligible[-1][1]
        else:
            # A pre-reviewed clip can touch each preset block without occupying every window.
            windows = []
            minimum = policy["minimum_test_block_trials"]
            for i, group in enumerate(recordings, 1):
                if group[0]["filename_clock"][:8] != dominant:
                    continue
                start = 0
                for end in range(len(group) + 1):
                    if end == len(group) or group[end]["video_path"] in reserved:
                        if end - start >= minimum:
                            windows.append((i, max(start, end - size), end))
                        start = end + 1
            if not windows:
                raise ValueError(f"No eligible test block for {cohort}.")
            i, start, end = windows[-1]
            group = recordings[i - 1]
            group_id = f"{cohort.replace('/', '-')}-g{i:02d}"
            blocks = [block for block in blocks if block[0] != group_id]
            chosen = f"{group_id}-clean-window"
            blocks.extend((group_id, f"{group_id}-{label}", batch)
                          for label, batch in (("before-window", group[:start]),
                                               ("clean-window", group[start:end]),
                                               ("after-window", group[end:])) if batch)
        for group_id, block_id, videos_in_block in blocks:
            split = "test" if block_id == chosen else "development"
            for video in videos_in_block:
                path = video["video_path"]
                reasons = ";".join(sorted(reserved.get(path, set())))
                assert split != "test" or not reasons
                assignments.append({
                    "video_id": video["trial_id"], "video_path": path,
                    "ground_truth": video["ground_truth"],
                    "specimen_type": video["specimen_type"] or "Empty",
                    "filename_clock": video["filename_clock"], "confirmed_session_id": "",
                    "inferred_recording_group": group_id, "split_block_id": block_id,
                    "split": split, "prior_review_roles": reasons,
                })
    with SPLIT.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=assignments[0].keys())
        writer.writeheader()
        writer.writerows(assignments)
    print("Frozen trial assignments:", Counter((a["specimen_type"], a["split"]) for a in assignments), flush=True)


def validate_config(cfg):
    w, h = cfg["width"], cfg["height"]
    boxes = cfg["roi_xyxy"]
    assert list(boxes) == ["coin", "battery", "gap", "full_plot"]
    phase2a = json.loads((HERE.parent / "phase2a" / "settings.json").read_text(encoding="utf-8"))
    assert cfg["hsv"] == phase2a["hsv"]
    for name in ("coin", "gap", "full_plot", "battery"):
        source = ROI["regions"]["valid_plot" if name == "full_plot" else name]
        box = list(pixel_box(source, w, h))
        if name == "battery":
            box[0] = round(w * phase2a["roi"]["battery_left_extension_normalized"])
        assert boxes[name] == box
    assert cfg["edge"]["sides"] == ["right", "bottom"]
    assert cfg["edge"]["width_pixels"] > 0
    assert not any(cfg[key] for key in ("background_subtraction", "crosshair_suppression", "exclude_edge_pixels"))


def extract_clip(video, cfg):
    root = ROOT / cfg["raw_root"]
    path = root / video["video_path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != video["sha256"]:
        raise ValueError(f"Input hash changed: {path}")
    assert video["resolution"] == [cfg["width"], cfg["height"]]
    frames = decode(path, tuple(video["resolution"]))
    assert len(frames) == video["decoded_frames"]
    assert len(video["packet_pts_step_ticks"]) == 1 and video["first_packet_pts"] == 0
    dt = Fraction(video["pts_time_base"]) * video["packet_pts_step_ticks"][0]
    assert dt > 0
    numbers = np.arange(len(frames))
    t = numbers * float(dt)
    boxes = cfg["roi_xyxy"]
    x0, y0, x1, y1 = boxes["full_plot"]
    edge = cfg["edge"]["width_pixels"]
    # Disjoint strips keep the lower-right corner from being counted twice.
    edge_boxes = ((x1-edge, y0, x1, y1-edge), (x0, y1-edge, x1, y1))
    regions = ((boxes["coin"],), (boxes["battery"],), (boxes["gap"],), edge_boxes, (boxes["full_plot"],))
    result = np.empty((len(frames), 10))
    for start in range(0, len(frames), 24):
        stop = min(start + 24, len(frames))
        warm_area, warm_chroma, cool_area, cool_chroma = hsv_evidence(frames[start:stop], cfg["hsv"])
        for i, rects in enumerate(regions):
            denom = sum((c-a)*(d-b) for a, b, c, d in rects)
            for j, pixels in enumerate((warm_area, warm_chroma) if i == 0 else (cool_area, cool_chroma)):
                total = sum(np.sum(pixels[:, b:d, a:c], axis=(1, 2), dtype=np.int64) for a, b, c, d in rects)
                result[start:stop, 2*i+j] = total / (denom * (255 if j else 1))
    assert np.isfinite(result).all() and np.all((result >= 0) & (result <= 1))
    return t, result


def extract(cfg, rows, jobs):
    validate_config(cfg)
    by_id = {v["trial_id"]: v for v in rows}
    with SPLIT.open(newline="", encoding="utf-8") as f:
        assignments = list(csv.DictReader(f))
    assert len(assignments) == len({a["video_id"] for a in assignments}) == len(by_id)
    assert {a["video_id"] for a in assignments} == set(by_id)
    for a in assignments:
        assert a["video_path"] == by_id[a["video_id"]]["video_path"]
        assert a["split"] in ("test", "development") and (not a["prior_review_roles"] or a["split"] == "development")
    files = ("features", "trial_metadata")
    staged = {name: OUT / f"{name}.csv.part" for name in files}
    with (
        staged["features"].open("w", newline="", encoding="utf-8") as f,
        staged["trial_metadata"].open("w", newline="", encoding="utf-8") as m,
        ThreadPoolExecutor(max_workers=jobs) as pool,
    ):
        detail, meta = csv.writer(f), csv.writer(m)
        detail.writerow(COLUMNS)
        meta.writerow((*assignments[0].keys(), "width", "height", "decoded_frame_count", "fps",
                       "frame_interval_seconds", "clip_duration_seconds", "first_packet_pts", "pts_time_base",
                       "pts_step_ticks", "physical_event_onset_seconds", "sha256", "feature_config_id"))
        ordered = [by_id[a["video_id"]] for a in assignments]
        results = pool.map(lambda v: extract_clip(v, cfg), ordered)
        for index, (a, video, (t, features)) in enumerate(zip(assignments, ordered, results), 1):
            for n, (seconds, values) in enumerate(zip(t, features)):
                detail.writerow((a["video_id"], n, f"{seconds:.9f}", a["split"], *(f"{value:.8f}" for value in values)))
            meta.writerow((*a.values(), *video["resolution"], len(t), video["avg_frame_rate_fraction"],
                           f"{t[1]:.12f}", video["duration_seconds"], video["first_packet_pts"],
                           video["pts_time_base"], video["packet_pts_step_ticks"][0], "",
                           video["sha256"], cfg["id"]))
            if index % 50 == 0 or index == len(assignments):
                print(f"Extracted {index}/{len(assignments)} trials", flush=True)
    for name in files:
        staged[name].replace(OUT / f"{name}.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze-split", "extract"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    cfg, rows = load_inputs()
    if args.action == "freeze-split":
        freeze_split(cfg, rows)
    else:
        extract(cfg, rows, args.jobs)


if __name__ == "__main__":
    main()
