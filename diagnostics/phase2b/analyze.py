"""Verify the Phase 2B export, then summarize development trials only."""

from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from diagnostics.phase2a.run import font, hsv_evidence
from diagnostics.phase2b.run import CONFIG, COLUMNS, HERE, KEYS, MANIFEST, OUT, ROOT, SPLIT, decode

SPECIMENS = ("CR1620", "CR1632", "CR2032", "Nickel", "Penny", "Quarter", "Empty")
COLORS = ("#1764ad", "#a3620e", "#158577")
MARKERS = (0.10, 0.03)  # Descriptive band markers, not classification thresholds.


def read_table(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_edge_example(meta, development):
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    video_id = next(iter(development))
    path = ROOT / cfg["raw_root"] / meta[video_id]["video_path"]
    width, height = cfg["width"], cfg["height"]
    index = len(development[video_id]) // 2
    frame = decode(path, (width, height))[index:index+1]
    _, _, cool, chroma = hsv_evidence(frame, cfg["hsv"])
    x0, y0, x1, y1 = cfg["roi_xyxy"]["full_plot"]
    margin = cfg["edge"]["width_pixels"]
    y, x = np.ogrid[:height, :width]
    valid = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    union = valid & ((x >= x1-margin) | (y >= y1-margin))
    expected = [cool[0][union].mean(), chroma[0][union].mean() / 255]
    actual = development[video_id][index][7:9]
    assert np.allclose(expected, actual, atol=5.01e-9, rtol=0)
    return {"video_id": video_id, "frame_index": index, "edge_pixels": int(union.sum())}


def verify_and_read_development():
    split = {r["video_id"]: r for r in read_table(SPLIT)}
    metadata = {r["video_id"]: r for r in read_table(OUT / "trial_metadata.csv")}
    raw = {r["trial_id"]: r for r in json.loads(MANIFEST.read_text(encoding="utf-8"))["videos"]}
    assert len(split) == len(metadata) == len(raw) == 804
    assert len(read_table(SPLIT)) == len(read_table(OUT / "trial_metadata.csv")) == 804
    assert set(split) == set(metadata) == set(raw)
    roles = defaultdict(set)
    for video_id, meta in metadata.items():
        assert all(meta[key] == val for key, val in split[video_id].items())
        assert int(meta["decoded_frame_count"]) == raw[video_id]["decoded_frames"]
        assert meta["sha256"] == raw[video_id]["sha256"]
        roles[meta["split_block_id"]].add(meta["split"])
        if meta["prior_review_roles"]:
            assert meta["split"] == "development"
        assert not meta["confirmed_session_id"]
    assert all(len(splits) == 1 for splits in roles.values())
    phase2a = read_table(HERE.parent / "phase2a" / "temporal_features.csv")
    reference = {(r["video_path"], int(r["frame_index"])): r for r in phase2a}
    reserve = json.loads((HERE.parent / "phase2a" / "development_clips.json").read_text(encoding="utf-8"))
    by_path = {r["video_path"]: r for r in split.values()}
    assert all(by_path[r["video_path"]]["split"] == "development" for r in reserve)
    counts = Counter()
    development = defaultdict(list)
    previous = {}
    checked_reference = 0
    phase2a_for = dict(zip(KEYS, ("coin_warm", "battery_cool", "gap_cool", None, "full_plot_cool")))
    with (OUT / "features.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == COLUMNS
        for row in reader:
            key = row["video_id"]
            meta = metadata[key]
            assert row["split"] == meta["split"]
            n, t = int(row["frame_index"]), float(row["timestamp_seconds"])
            dt = Fraction(meta["pts_time_base"]) * int(meta["pts_step_ticks"])
            assert n == counts[key] and math.isfinite(t) and abs(t - float(n * dt)) <= 5.01e-10
            assert n == 0 or t > previous[key]
            counts[key] += 1
            previous[key] = t
            values = [float(row[name]) for name in COLUMNS[4:]]
            assert all(math.isfinite(v) and 0 <= v <= 1 for v in values)
            if meta["split"] != "development":
                continue
            development[key].append([t, *values])
            ref = reference.get((meta["video_path"], n))
            if ref:
                for name, source in phase2a_for.items():
                    if source is None:  # Phase 2A recorded a four-sided edge ring.
                        continue
                    for measure, prev in (("area", "hsv_area_fraction"), ("chroma", "chroma_0_to_1")):
                        assert abs(float(row[f"{name}_{measure}"]) - float(ref[f"{source}_{prev}"])) < 1.01e-8
                checked_reference += 1
    assert len(counts) == 804 and sum(counts.values()) == 131420
    assert all(counts[k] == int(v["decoded_frame_count"]) for k, v in metadata.items())
    assert checked_reference == len(reference) == 4247
    splits = Counter(r["split"] for r in split.values())
    print(f"Verified {sum(counts.values()):,} rows, {len(counts)} trials, and {checked_reference:,} Phase 2A rows.", flush=True)
    audit = {"trials_by_split": dict(splits),
             "frames_by_split": {label: sum(counts[k] for k, v in metadata.items() if v["split"] == label) for label in splits},
             "frame_rows_total": sum(counts.values()), "phase2a_parity_rows": checked_reference,
             "reserved_trials": sum(bool(r["prior_review_roles"]) for r in split.values()),
             "inferred_recording_groups": len({r["inferred_recording_group"] for r in split.values()}),
             "split_blocks": len(roles),
             "edge_union_crosscheck": check_edge_example(metadata, development),
             "split_file_sha256": hashlib.sha256(SPLIT.read_bytes()).hexdigest(),
             "config_file_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest()}
    return metadata, development, audit


def excursions(mask):
    changes = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


def clip_metrics(t, values):
    dt = float(np.median(np.diff(t)))
    metrics = []
    for values_of_one_definition, marker in zip(values.T, MARKERS):
        runs = excursions(values_of_one_definition >= marker)
        high = values_of_one_definition > np.quantile(values_of_one_definition, 0.9)
        spikes = sum(1 <= end - start <= 3 for start, end in excursions(high))
        returns = any((start - previous_end) * dt >= 0.5 for (_, previous_end), (start, _) in zip(runs, runs[1:]))
        metrics.append({
            "mean_percent": float(values_of_one_definition.mean() * 100),
            "p95_percent": float(np.quantile(values_of_one_definition, 0.95) * 100),
            "frame_step_p95_pp": float(np.quantile(np.abs(np.diff(values_of_one_definition)), 0.95) * 100),
            "seconds_above_descriptive_marker": sum(end - start for start, end in runs) * dt,
            "longest_seconds_above_descriptive_marker": max((end-start for start, end in runs), default=0) * dt,
            "short_high_runs_1_to_3_frames": spikes,
            "separated_marker_excursions": bool(returns),
        })
    return metrics


def draw_examples(examples):
    canvas = Image.new("RGB", (1430, 1740), "#f4f7fa")
    d = ImageDraw.Draw(canvas)
    d.text((25, 15), "Detector-screen temporal features | development trials", font=font(28), fill="#22324c")
    d.text((25, 56), "One clip per type, selected at the median clip-mean Battery chroma. All panels share the same y scale.",
           font=font(17), fill="#3e4e61")
    maximum = max(values[:, 2:8].max() for _, _, _, values in examples)
    ymax = max(.1, math.ceil(maximum * 10) / 10)
    for i, (specimen, video_id, t, values) in enumerate(examples):
        ytop = 100 + i * 226
        d.text((25, ytop), f"{specimen} | {video_id}", font=font(19), fill="#22324c")
        for k in range(2):
            x0, y0, width, height = 75 + k * 700, ytop + 36, 620, 145
            label = ("HSV-positive area (%)", "Continuous chroma (% of full scale)")[k]
            d.text((x0 + width, y0 - 7), label, font=font(14), fill="#3e4e61", anchor="rb")
            for fraction in np.linspace(0, 1, 5):
                y = y0 + (1-fraction)*height
                d.line((x0, y, x0+width, y), fill="#d6dde7")
                d.text((x0-7, y), f"{fraction * ymax * 100:.1f}", font=font(13), fill="#3e4e61", anchor="rm")
            for seconds in range(0, 11, 2):
                x = x0 + width * seconds / 10
                d.text((x, y0+height+7), str(seconds), font=font(13), fill="#3e4e61", anchor="mt")
            for j, color in enumerate(COLORS):
                line = values[:, 2 + 2*j + k]
                d.line(list(zip(x0 + width * t / 10, y0 + height * (1 - line/ymax))), fill=color, width=2)
    for x, label, color in zip((260, 530, 780), ("Battery ROI", "Gap ROI", "Right/bottom edge"), COLORS):
        d.line((x, 1700, x+30, 1700), fill=color, width=3)
        d.text((x+40, 1700), label, font=font(15), fill="#22324c", anchor="lm")
    d.text((1040, 1700), "Time from clip start (s)", font=font(15), fill="#22324c", anchor="lm")
    canvas.save(HERE / "development_time_domain.png")
    return ymax


def main():
    meta, development, audit = verify_and_read_development()
    metrics_by_type = {}
    plots = []
    for specimen in SPECIMENS:
        examples = sorted((k, np.asarray(v)) for k, v in development.items() if meta[k]["specimen_type"] == specimen)
        ranked = sorted(examples, key=lambda pair: (pair[1][:, 4].mean(), pair[0]))
        example_id, example = ranked[len(ranked)//2]
        plots.append((specimen, example_id, example[:, 0], example[:, 1:]))
        regional = {}
        for index, name in enumerate(KEYS[1:4], 1):
            trial_metrics = [clip_metrics(v[:, 0], v[:, 1+2*index:3+2*index]) for _, v in examples]
            regional[name] = {}
            for definition, measure in enumerate(("area", "chroma")):
                fields = trial_metrics[0][definition]
                regional[name][measure] = {field: (int(sum(row[definition][field] for row in trial_metrics))
                    if field == "separated_marker_excursions" else
                    float(np.median([row[definition][field] for row in trial_metrics]))) for field in fields}
        metrics_by_type[specimen] = {"development_trials": len(examples), "example_video_id": example_id,
                                     "regions": regional}
    ymax = draw_examples(plots)
    report = {"integrity": audit, "development_only": True,
              "time_domain_markers": dict(zip(("area", "chroma"), MARKERS)),
              "figure_shared_ymax_fraction": ymax,
              "metrics_by_specimen_type": metrics_by_type}
    (HERE / "development_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved development-only time-domain plots and summary.", flush=True)


if __name__ == "__main__":
    main()
