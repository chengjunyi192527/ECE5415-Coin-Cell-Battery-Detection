"""Development-only Hann periodograms and ROI comparisons."""

from collections import defaultdict
import csv
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DATA = ROOT / "Data" / "processed"
OUT = ROOT / "results" / "frequency_analysis"
REGIONS = ("coin_warm", "battery_cool", "gap_cool", "edge_cool")
FEATURES = tuple(f"{r}_{m}" for r in REGIONS for m in ("area", "chroma"))
CLASSES = ("Battery", "Coin", "Empty")
TYPES = ("CR1620", "CR1632", "CR2032", "Nickel", "Penny", "Quarter", "Empty")
LABELS = ("0-1 Hz", "1-3 Hz", "3-6 Hz", "6 Hz-Nyquist")
POWER_FLOOR = 1e-14


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        yield from csv.DictReader(file)


def write_csv(name, records):
    with (OUT / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_development():
    prior = json.loads((ROOT / "diagnostics/phase2b/development_summary.json").read_text(encoding="utf-8"))
    config = DATA / "feature_config.json"
    split = DATA / "dataset_split.csv"
    definitions = DATA / "feature_definitions.md"
    assert digest(split) == prior["integrity"]["split_file_sha256"]
    assert digest(config) == prior["integrity"]["config_file_sha256"]
    cfg = json.loads(config.read_text(encoding="utf-8"))
    allowed = {r["video_id"]: r for r in rows(split) if r["split"] == "development"}
    meta = {r["video_id"]: r for r in rows(DATA / "trial_metadata.csv") if r["video_id"] in allowed}
    assert len(allowed) == len(meta) == 608
    assert set(allowed) == set(meta)
    dev = defaultdict(list)
    for r in rows(DATA / "features.csv"):
        key = r["video_id"]
        if key not in allowed:
            continue
        assert r["split"] == "development" and int(r["frame_index"]) == len(dev[key])
        dev[key].append([float(r["timestamp_seconds"]), *[float(r[c]) for c in FEATURES]])
    assert set(dev) == set(allowed) and sum(map(len, dev.values())) == 99367
    for key, values in dev.items():
        m = meta[key]
        assert all(m[k] == v for k, v in allowed[key].items())
        assert m["feature_config_id"] == cfg["id"]
        values = np.asarray(values)
        dt = float(Fraction(m["pts_time_base"]) * int(m["pts_step_ticks"]))
        assert len(values) == int(m["decoded_frame_count"])
        assert np.isfinite(values).all() and np.all((values[:, 1:] >= 0) & (values[:, 1:] <= 1))
        assert np.allclose(values[:, 0], np.arange(len(values)) * dt, atol=5.01e-10, rtol=0)
        dev[key] = values
    fingerprints = {"split_sha256": digest(split), "config_sha256": digest(config),
                    "feature_definitions_sha256": digest(definitions), "feature_config_id": cfg["id"]}
    return meta, dev, prior["metrics_by_specimen_type"], fingerprints


def periodogram(x, fs):
    """Columns are signals. Return a one-sided PSD and bin power on the native axis."""
    n = len(x)
    mean = x.mean(axis=0)
    ac = x - mean
    w = np.hanning(n + 1)[:-1]  # Periodic Hann for the N-point DFT.
    windowed = w[:, None] * ac
    z = np.fft.rfft(windowed, axis=0)
    s = np.abs(z)**2 / (fs * np.sum(w*w))
    s[1:-1 if n % 2 == 0 else None] *= 2
    f = np.fft.rfftfreq(n, d=1/fs)
    p = s * (fs/n)
    target = np.sum(windowed*windowed, axis=0) / np.sum(w*w)
    error = np.max(np.abs(p.sum(axis=0) - target))
    assert np.allclose(p.sum(axis=0), target, atol=1e-15, rtol=1e-12)
    ac_power = p[1:].sum(axis=0)
    shape = np.divide(s, ac_power, out=np.zeros_like(s), where=ac_power > POWER_FLOOR)
    shape[0] = 0
    assert np.allclose(shape.sum(axis=0) * fs/n, ac_power > POWER_FLOOR, atol=1e-12, rtol=0)
    return mean, ac, f, s, p, shape, ac_power, float(error)


@lru_cache(maxsize=None)
def overlap_weights(n, fs, destination_edges):
    f = np.fft.rfftfreq(n, d=1/fs)
    edges = np.r_[0.0, (f[1:] + f[:-1]) / 2, fs / 2]
    target = np.asarray(destination_edges)
    overlap = np.maximum(0, np.minimum(target[1:, None], edges[None, 1:])
                         - np.maximum(target[:-1, None], edges[None, :-1]))
    return overlap / np.diff(edges)[None, :]


def safe_correlation(x, y):
    a = x-x.mean()
    b = y-y.mean()
    power = np.dot(a, a) * np.dot(b, b)
    return None if power <= POWER_FLOOR**2 else float(np.clip(np.dot(a, b)/np.sqrt(power), -1, 1))


def lagged(x, y, fs):
    limit = int(fs)
    options = []
    for lag in range(-limit, limit+1):
        # Positive lag pairs b[n] with the comparison ROI's later samples.
        a = x[max(0, -lag):len(x)-max(0, lag)]
        b = y[max(0, lag):len(x)-max(0, -lag)]
        value = safe_correlation(a, b)
        if value is not None:
            options.append((value, lag/fs))
    return max(options, key=lambda pair: (abs(pair[0]), -abs(pair[1]))) if options else (None, None)


def self_check():
    for n in (63, 64):
        fs = 18.0
        i = np.arange(n)
        k = n//2
        x = np.column_stack((np.full(n, 0.2), np.cos(2*np.pi*7*i/n),
                             np.cos(2*np.pi*k*i/n), np.sin(2*np.pi*3.32*i/n)))
        mu, ac, f, s, p, shape, power, error = periodogram(x, fs)
        w = np.hanning(n+1)[:-1]
        direct = np.exp(-2j*np.pi*np.outer(np.arange(k+1), i)/n) @ (ac*w[:, None])
        factors = np.full(k+1, 2.0)
        factors[0] = 1
        if n % 2 == 0:
            factors[-1] = 1
        reference = factors[:, None]*np.abs(direct)**2 / (fs*np.sum(w*w))
        assert np.allclose(s, reference, atol=1e-13, rtol=1e-11)
        assert np.isclose(mu[0], 0.2) and not np.any(shape[:, 0])
        assert np.argmax(s[:, 1]) == 7
        assert s[-1, 2] > 0 and error < 1e-13
        if n % 2 == 0:
            assert np.argmax(s[:, 2]) == k
        assert np.allclose(overlap_weights(n, fs, (0, 1, 3, 6, fs/2)).sum(axis=0), 1)
    assert safe_correlation(np.zeros(5), np.arange(5)) is None


def distribution(records, metric):
    v = np.asarray([r[metric] for r in records if r[metric] is not None])
    if not len(v):
        return {f"{metric}_{k}": None for k in ("q25", "median", "q75", "n")}
    q = np.quantile(v, [.25, .5, .75])
    return dict(zip((f"{metric}_{k}" for k in ("q25", "median", "q75", "n")), [*map(float, q), len(v)]))


def analyze():
    self_check()
    meta, development, examples, fingerprints = load_development()
    keys = sorted(development)
    fs_values = {key: 1/float(Fraction(meta[key]["pts_time_base"]) * int(meta[key]["pts_step_ticks"])) for key in keys}
    step = 0.1
    shared_end = np.floor(min(fs_values.values())/2/step)*step
    shared = tuple(np.round(np.arange(round(shared_end/step)+1) * step, 10))
    records, spatial, trials = [], [], {}
    energy_error = 0.
    for key in keys:
        raw = development[key]
        m = meta[key]
        fs, n = fs_values[key], len(raw)
        mean, ac, f, psd, p, shape, power, error = periodogram(raw[:, 1:], fs)
        energy_error = max(energy_error, error)
        ac_bins = p.copy()
        ac_bins[0] = 0
        band = overlap_weights(n, fs, (0, 1, 3, 6, fs/2)) @ ac_bins
        assert np.allclose(band.sum(axis=0), power, atol=1e-15, rtol=1e-12)
        shares = np.divide(band, power, out=np.zeros_like(band), where=power > POWER_FLOOR)
        align = overlap_weights(n, fs, shared) @ ac_bins / step
        aligned_shapes = np.divide(align, power, out=np.zeros_like(align), where=power > POWER_FLOOR)
        assert np.all(np.sum(align, axis=0)*step <= power + 1e-14)
        label, subtype = m["ground_truth"], m["specimen_type"]
        variance = np.mean(ac**2, axis=0)
        for j, feature in enumerate(FEATURES):
            valid = bool(power[j] > POWER_FLOOR)
            dominant = f[1+np.argmax(p[1:, j])] if valid else None
            row = {"video_id": key, "class": label, "specimen_type": subtype,
                   "inferred_recording_group": m["inferred_recording_group"],
                   "n": n, "fps": fs, "bin_spacing_hz": fs/n, "nyquist_hz": fs/2,
                   "feature": feature, "raw_mean": mean[j], "raw_dc_power": mean[j]**2,
                   "temporal_variance": variance[j], "window_residual_dc_power": p[0, j],
                   "total_ac_power": power[j], "shape_defined": valid, "peak_frequency_hz": dominant}
            for i, code in enumerate(("0_1", "1_3", "3_6", "6_nyq")):
                row[f"absolute_{code}"] = band[i, j]
                row[f"relative_{code}"] = shares[i, j] if valid else None
            row["high_3_nyq_to_low_0_1_ratio"] = band[2:, j].sum()/band[0, j] if band[0, j] > POWER_FLOOR else None
            records.append(row)
        for measure in (0, 1):
            j = 2 + measure
            for comparison, k in (("Gap", 4+measure), ("Edge", 6+measure)):
                peak_r, lag = lagged(ac[:, j], ac[:, k], fs)
                overlap = np.minimum(shares[:, j], shares[:, k]).sum()
                spatial.append({"video_id": key, "class": label, "specimen_type": subtype,
                                "measure": ("area", "chroma")[measure], "comparison": comparison,
                                "pearson_r": safe_correlation(ac[:, j], ac[:, k]),
                                "max_absolute_lag_r_signed": peak_r, "lag_seconds": lag,
                                "band_share_overlap": overlap if min(power[j], power[k]) > POWER_FLOOR else None,
                                "same_strongest_band": int(np.argmax(band[:, j]) == np.argmax(band[:, k]))
                                if min(power[j], power[k]) > POWER_FLOOR else None})
        trials[key] = {"raw": raw, "ac": ac, "f": f, "psd": psd, "shape": shape,
                       "bin_power": p, "align": align, "align_shape": aligned_shapes,
                       "power": power, "class": label, "type": subtype}
    metrics = ("raw_mean", "temporal_variance", "total_ac_power", "peak_frequency_hz",
               "absolute_0_1", "absolute_1_3", "absolute_3_6", "absolute_6_nyq",
               "relative_0_1", "relative_1_3", "relative_3_6", "relative_6_nyq", "high_3_nyq_to_low_0_1_ratio")
    summary = []
    spatial_summary = []
    for level, field, groups in (("class", "class", CLASSES), ("specimen_type", "specimen_type", TYPES)):
        for group in groups:
            for feature in FEATURES:
                subset = [r for r in records if r[field] == group and r["feature"] == feature]
                summary.append({"group_level": level, "group": group, "feature": feature, "n_trials": len(subset),
                                **{k: v for name in metrics for k, v in distribution(subset, name).items()}})
            for label in ("area", "chroma"):
                for comparison in ("Gap", "Edge"):
                    subset = [r for r in spatial if r[field] == group and r["measure"] == label and r["comparison"] == comparison]
                    columns = ("pearson_r", "max_absolute_lag_r_signed", "lag_seconds", "band_share_overlap", "same_strongest_band")
                    spatial_summary.append({"group_level": level, "group": group, "measure": label, "comparison": comparison,
                                            "n_trials": len(subset),
                                            "same_strongest_band_fraction": sum(r["same_strongest_band"] == 1 for r in subset) /
                                            max(1, sum(r["same_strongest_band"] is not None for r in subset)),
                                            **{k: v for name in columns for k, v in distribution(subset, name).items()}})
    assert len(records) == 608*8 and len(spatial) == 608*4
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv("trial_frequency_features.csv", records)
    write_csv("frequency_band_summary.csv", summary)
    write_csv("spatial_relationships.csv", spatial)
    write_csv("spatial_summary.csv", spatial_summary)
    np.savez_compressed(OUT / "development_native_spectra.npz", video_ids=keys, features=FEATURES,
                        spectrum_offsets=np.r_[0, np.cumsum([len(trials[k]["f"]) for k in keys])],
                        frame_offsets=np.r_[0, np.cumsum([len(trials[k]["ac"]) for k in keys])],
                        f_hz=np.concatenate([trials[k]["f"] for k in keys]),
                        timestamps_seconds=np.concatenate([trials[k]["raw"][:, 0] for k in keys]),
                        demeaned=np.concatenate([trials[k]["ac"] for k in keys]),
                        psd=np.concatenate([trials[k]["psd"] for k in keys]),
                        bin_power=np.concatenate([trials[k]["bin_power"] for k in keys]),
                        normalized_ac_psd=np.concatenate([trials[k]["shape"] for k in keys]))
    stats = {**fingerprints, "trials": len(keys), "frames": sum(len(v) for v in development.values()),
             "sorted_sample_rate_range_hz": [min(fs_values.values()), max(fs_values.values())],
             "bin_spacing_range_hz": [min(fs_values[k]/len(development[k]) for k in keys),
                                      max(fs_values[k]/len(development[k]) for k in keys)],
             "max_parseval_abs_error": energy_error, "shared_bin_edges_hz": shared,
             "power_floor": POWER_FLOOR, "undefined_shapes": sum(not r["shape_defined"] for r in records),
             "example_trials": {kind: item["example_video_id"] for kind, item in examples.items()}}
    (OUT / "analysis_audit.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf-8")
    return trials, records, summary, np.asarray(shared), stats


def main():
    from diagnostics.phase3a.figures import make_figures
    trials, records, summary, shared, stats = analyze()
    make_figures(trials, records, shared, stats)
    print(f"Analyzed {len(trials)} development trials, {len(records)} spectra. Parseval max error {stats['max_parseval_abs_error']:.3g}.")


if __name__ == "__main__":
    main()
