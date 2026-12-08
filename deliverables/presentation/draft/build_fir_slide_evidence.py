"""Plot the archived FIR coefficients and one frozen development example."""

import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCHIVE = ROOT / "results" / "filter_design"
DATA = ROOT / "Data" / "processed"
OUT = HERE / "slide7_assets"
TRIAL = "Battery/CR2032/20250410_150935_p"
BANDS = ("low", "mid", "high")
COLORS = ("#1764AC", "#168074", "#BB5B26")
INK, MUTED, GRID, RECON = "#20262C", "#52616B", "#DCE2E7", "#8656A2"
SCALE = 3


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def bank(path, order, sample_rate=None):
    entries = [r for r in rows(path) if int(r["taps"]) == order + 1
               and (sample_rate is None or float(r["sampling_hz"]) == sample_rate)]
    h = np.asarray([[float(r["coefficient"]) for r in sorted(
        (r for r in entries if r["band"] == name), key=lambda r: int(r["k"]))] for name in BANDS])
    impulse = np.zeros(order + 1)
    impulse[order // 2] = 1
    assert h.shape == (3, order + 1)
    np.testing.assert_allclose(h.sum(axis=0), impulse, atol=1e-15)
    np.testing.assert_allclose(h.sum(axis=1), [1, 0, 0], atol=1e-15)
    return h


def page(width, height):
    img = Image.new("RGB", (width * SCALE, height * SCALE), "white")
    return img, ImageDraw.Draw(img)


def label(draw, x, y, text, size=14, color=INK, anchor="lt", bold=False):
    font = ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", round(size * SCALE))
    draw.text((x * SCALE, y * SCALE), text, font=font, fill=color, anchor=anchor)


def line(draw, points, color=GRID, width=1):
    draw.line([(x * SCALE, y * SCALE) for x, y in points], fill=color, width=round(width * SCALE))


def response_plot(h, order):
    f = np.linspace(0, 9, 801)
    magnitude = np.abs(h @ np.exp(-2j * np.pi * np.outer(np.arange(order + 1), f / 18)))
    img, d = page(535, 168)
    x0, x1, y0, y1 = 40, 520, 37, 121
    xx = lambda a: x0 + (x1 - x0) * a / 9
    yy = lambda a: y1 - (y1 - y0) * a / 1.1
    label(d, 0, 3, "Magnitude Response |H(f)|", size=15, bold=True)
    for i, (name, color) in enumerate(zip(("Low-pass", "Band-pass", "High-pass"), COLORS)):
        x = 240 + i * 93
        line(d, [(x, 9), (x + 14, 9)], color, 2)
        label(d, x + 20, 3, name, size=13, color=color, bold=True)
    for tick in (0, .5, 1):
        y = yy(tick)
        line(d, [(x0, y), (x1, y)])
        label(d, x0 - 7, y, f"{tick:g}", size=14, color=MUTED, anchor="rm")
    for tick in (0, 1, 3, 6, 9):
        label(d, xx(tick), y1 + 6, str(tick), size=14, color=MUTED, anchor="mt")
    for edge in (1, 3):
        for y in range(y0, y1, 8):
            line(d, [(xx(edge), y), (xx(edge), min(y + 4, y1))], "#9CA6AE")
    for name, center, color in zip(("0–1 Hz", "1–3 Hz", "3–9 Hz"), (.5, 2, 6), COLORS):
        label(d, xx(center), 22, name, size=13, color=color, anchor="mt", bold=True)
    for values, color in zip(magnitude, COLORS):
        line(d, zip(xx(f), yy(values)), color, 2)
    label(d, (x0 + x1) / 2, y1 + 27, "Temporal Frequency (Hz)", size=15, anchor="mt")
    img.save(OUT / f"magnitude_order_{order}.png")


def waveform_plot(t, original, outputs, reconstructed):
    img, d = page(580, 345)
    x0, x1, end = 54, 566, math.ceil(t[-1])
    xx = lambda a: x0 + (x1 - x0) * a / end
    panels = (
        ("Original Input Signal", [original, reconstructed], [INK, RECON], 0, 8),
        ("Low-frequency Output", [outputs[0]], [COLORS[0]], 0, 6),
        ("Mid-frequency Output", [outputs[1]], [COLORS[1]], -2, 2),
        ("High-frequency Output", [outputs[2]], [COLORS[2]], -2, 3),
    )
    for i, (title, curves, colors, lo, hi) in enumerate(panels):
        top, bottom = 29 + 77 * i, 78 + 77 * i
        yy = lambda a: bottom - (bottom - top) * (a - lo) / (hi - lo)
        if i == 0:
            line(d, [(x0, top - 14), (x0 + 18, top - 14)], INK, 2)
            label(d, x0 + 25, top - 22, title, size=15, bold=True)
            for x in (274, 281, 288):
                line(d, [(x, top - 14), (x + 4, top - 14)], RECON, 2)
            label(d, 300, top - 22, "Reconstructed Signal", size=15, color=RECON, bold=True)
        else:
            label(d, x0, top - 22, title, size=15, color=colors[0], bold=True)
        for tick in (lo, 0, hi) if lo < 0 else (lo, hi):
            y = yy(tick)
            line(d, [(x0, y), (x1, y)])
            label(d, x0 - 9, y, f"{tick:g}", size=14, color=MUTED, anchor="rm")
        for tick in range(0, end + 1, 2):
            line(d, [(xx(tick), top), (xx(tick), bottom)])
            if i == 3:
                label(d, xx(tick), bottom + 6, str(tick), size=14, color=MUTED, anchor="mt")
        line(d, [(x0, top), (x0, bottom)], "#BCC6CE")
        for j, (curve, color) in enumerate(zip(curves, colors)):
            y = curve * 100
            assert y.min() >= lo and y.max() <= hi, (title, y.min(), y.max())
            points = list(zip(xx(t), yy(y)))
            if i == 0 and j == 1:
                for k in range(0, len(points) - 1, 6):
                    segment = points[k:k + 4]
                    if len(segment) > 1:
                        line(d, segment, color, 2.2)
            else:
                line(d, points, color, 2)
    label(d, (x0 + x1) / 2, 329, "Time (s)", size=15, anchor="mt")
    img.save(OUT / "development_trial_aligned_channels.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metadata = next(r for r in rows(DATA / "trial_metadata.csv") if r["video_id"] == TRIAL)
    split = next(r for r in rows(DATA / "dataset_split.csv") if r["video_id"] == TRIAL)
    assert metadata["split"] == split["split"] == "development"
    archived = next(r for r in rows(ARCHIVE / "student_bank_trial_diagnostics.csv")
                    if r["video_id"] == TRIAL and r["taps"] == "21" and r["feature"] == "battery_cool_chroma")
    fs = float(archived["sampling_hz"])
    frame = [r for r in rows(DATA / "features.csv") if r["video_id"] == TRIAL]
    assert len(frame) == int(metadata["decoded_frame_count"])
    assert all(r["split"] == "development" and int(r["frame_index"]) == i for i, r in enumerate(frame))
    t = np.array([float(r["timestamp_seconds"]) for r in frame])
    x = np.array([float(r["battery_cool_chroma"]) for r in frame])
    np.testing.assert_allclose(t, np.arange(len(t)) / fs, atol=1e-8)
    h = bank(ARCHIVE / "student_bank_coefficients_actual_fs.csv", 20, fs)
    delay = 10
    centers = np.arange(delay, len(x) - delay)
    y = np.stack([np.convolve(x, channel, mode="full")[centers + delay] for channel in h])
    reconstructed = y.sum(axis=0)
    example_error = float(np.max(np.abs(reconstructed - x[centers])))
    assert example_error < 1e-14
    keep = (centers >= 25) & (centers < len(x)-25)
    assert keep.sum() == int(archived["matched_frames"])
    np.testing.assert_allclose(np.max(y[0, keep]), float(archived["matched_fir_low_peak"]), atol=1e-14)
    for order in (20, 30):
        response_plot(bank(ARCHIVE / "student_bank_coefficients_reference_fs.csv", order), order)
    waveform_plot(t[centers], x[centers], y, reconstructed)
    provenance = {"video_id": TRIAL, "partition": "development", "feature": "battery_cool_chroma",
                  "feature_source": "Data/processed/features.csv", "coefficient_sample_rate_hz": fs,
                  "filter_order": 20, "group_delay_samples": delay, "source_centers_inclusive": [
                      int(centers[0]), int(centers[-1])], "example_max_error": example_error,
                  "coefficient_source": "results/filter_design/student_bank_coefficients_actual_fs.csv",
                  "response_reference_sample_rate_hz": 18,
                  "response_source": "results/filter_design/student_bank_coefficients_reference_fs.csv"}
    (OUT / "slide7_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
