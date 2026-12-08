"""Descriptive moving-average diagnostics and a student FIR verification harness."""

import argparse
from collections import defaultdict
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from diagnostics.phase3a.run import (FEATURES, POWER_FLOOR, load_development,
                                    periodogram, overlap_weights, distribution)
from diagnostics.phase3b.figures import (draw_baseline, draw_bank_response,
                                         draw_bank_comparison, draw_bank_examples, draw_bank_phase)

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "results" / "filter_design"
SETTINGS = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
MA = SETTINGS["moving_average_lengths"]


def moving_average(length):
    if length < 1 or length % 2 == 0:
        raise ValueError("Use a positive odd tap count.")
    return np.ones(length) / length


def causal(x, h):
    """Zero prehistory per trial; return only outputs observable during the clip."""
    return np.convolve(x, h, mode="full")[:len(x)]


def response(h, fs, f):
    return np.exp(-2j*np.pi*np.outer(f/fs, np.arange(len(h)))) @ h


def validate_student_bank(taps, length, fs):
    """Check a submitted (low, mid, high) bank, including causal reconstruction."""
    taps = np.asarray(taps)
    if taps.shape != (3, length) or not np.isrealobj(taps) or not np.isfinite(taps).all():
        raise ValueError("Expected three finite real FIRs of the requested length.")
    delta = np.zeros(length)
    delay = (length - 1)//2
    delta[delay] = 1
    f = np.linspace(0, fs/2, 2049)
    h = np.stack([response(channel, fs, f) for channel in taps])
    x = np.linspace(-1, 1, 101)**2
    y = np.stack([causal(x, channel) for channel in taps])
    reconstruction = {
        "symmetric_max_error": float(np.max(np.abs(taps - taps[:, ::-1]))),
        "impulse_sum_max_error": float(np.max(np.abs(taps.sum(axis=0) - delta))),
        "complex_response_sum_max_error": float(np.max(np.abs(h.sum(axis=0) - np.exp(-2j*np.pi*f*delay/fs)))),
        "causal_output_sum_max_error": float(np.max(np.abs(y.sum(axis=0) - causal(x, delta)))),
        "dc_gain_max_error": float(np.max(np.abs(taps.sum(axis=1) - [1, 0, 0]))),
    }
    if max(reconstruction.values()) > 1e-10:
        raise ValueError(f"Bank numerical validation failed: {reconstruction}")
    phased = h * np.exp(2j*np.pi*f*delay/fs)
    omega_step = 2*np.pi*(f[1]-f[0])/fs
    phase_delta = np.angle(h[:, 1:]*np.conj(h[:, :-1]))
    phase_ok = ((np.abs(h[:, 1:]) > 1e-3) & (np.abs(h[:, :-1]) > 1e-3)
                & (phased[:, 1:].real * phased[:, :-1].real > 0))
    phase_error = float(np.max(np.abs(phased.imag)))
    errors = [float(np.max(np.abs(-steps[mask]/omega_step-delay))) if mask.any() else None
              for steps, mask in zip(phase_delta, phase_ok)]
    if phase_error > 1e-10 or any(v is not None and v > 1e-8 for v in errors):
        raise ValueError("Unexpected phase or group-delay error.")
    reconstruction["phase_centered_imag_max_error"] = phase_error
    reconstruction["group_delay_max_error_samples_low_mid_high"] = errors
    reconstruction["prototype_dc_gain_1_and_3_hz"] = [float(taps[0].sum()), float((taps[0]+taps[1]).sum())]
    reconstruction["channel_dc_gain_low_mid_high"] = taps.sum(axis=1).tolist()
    probe = np.asarray([0, .5, 1, 2, 3, 4, min(6, fs/2), fs/2])
    reconstruction["gain_probe_hz"] = probe.tolist()
    reconstruction["gain_abs_low_mid_high"] = [np.abs(response(x, fs, probe)).tolist() for x in taps]
    reconstruction["group_delay_samples_away_from_zeros"] = delay
    # Descriptive probes with 0.5 Hz guard bands on either side of the candidate boundaries.
    lo, hi = SETTINGS["candidate_bank_boundaries_hz"]
    passbands = (f <= lo-.5, (f >= lo+.5) & (f <= hi-.5), f >= hi+.5)
    stopbands = (f >= lo+.5, (f <= lo-.5) | (f >= hi+.5), f <= hi-.5)
    gain = np.abs(h)
    reconstruction["max_passband_abs_deviation_from_unity"] = [
        float(np.max(np.abs(a[mask]-1))) for a, mask in zip(gain, passbands)]
    stop_gain = [float(a[mask].max()) for a, mask in zip(gain, stopbands)]
    reconstruction["max_stopband_magnitude"] = stop_gain
    reconstruction["stopband_attenuation_db_with_floor"] = (-20*np.log10(np.maximum(stop_gain, 1e-15))).tolist()
    transitions = []
    for lowpass in (h[0], h[0]+h[1]):
        crossings = [np.flatnonzero(np.abs(lowpass) <= level) for level in (.9, .1)]
        transitions.append(float(f[crossings[1][0]]-f[crossings[0][0]]) if all(len(c) for c in crossings) else None)
    reconstruction["prototype_first_90_to_10_percent_width_hz"] = transitions
    return reconstruction


def check_baseline(fs):
    freq = np.linspace(0, fs/2, 2049)
    results = {}
    for length in MA:
        h = moving_average(length)
        delay = (length-1)//2
        omega = 2*np.pi*freq/fs
        a = np.ones_like(omega)
        a[1:] = np.sin(length*omega[1:]/2)/(length*np.sin(omega[1:]/2))
        actual = response(h, fs, freq)
        theory_error = float(np.max(np.abs(actual - a*np.exp(-1j*omega*delay))))
        assert theory_error < 1e-12
        assert abs(h.sum()-1) < 1e-12
        assert np.allclose(causal(np.r_[1., np.zeros(length)], h)[:length], h)
        assert np.allclose(causal(np.ones(length*2), h)[length-1:], 1)
        x = np.arange(2*length) / length
        direct = np.array([sum(h[k]*x[n-k] for k in range(min(n+1, length))) for n in range(len(x))])
        assert np.allclose(causal(x, h), direct)
        assert np.allclose(causal(x, h)[:length], causal(x[:length], h))
        phase_step = np.angle(actual[1:]*np.conj(actual[:-1]))
        valid = (np.abs(a[1:]) > .01) & (np.abs(a[:-1]) > .01) & (a[1:]*a[:-1] > 0)
        delay_error = float(np.max(np.abs(-phase_step[valid]/np.diff(omega)[valid]-delay)))
        assert delay_error < 1e-9
        results[str(length)] = {"complex_response_error": theory_error, "group_delay_sample_error": delay_error}
    toy = [[.125, .75, .125], [.125, -.25, .125], [-.25, .5, -.25]]
    harness_check = validate_student_bank(toy, 3, fs)
    try:
        validate_student_bank(np.asarray(toy)*.9, 3, fs)
    except ValueError:
        pass
    else:
        raise AssertionError("Harness accepted a broken bank.")
    return {"moving_average": results, "synthetic_harness_check_only": harness_check}


def stable_center_pairs(x, h, common_delay):
    """Match signal centers offline; filter availability is still at n + D."""
    delay = (len(h)-1)//2
    end = len(x) - common_delay
    if common_delay < delay or end-common_delay < SETTINGS["minimum_stable_samples_for_summary"]:
        raise ValueError("Insufficient matched, full-support samples.")
    output = np.column_stack([causal(column, h) for column in x.T])
    return x[common_delay:end], output[common_delay+delay:end+delay]


def stats(x, fs):
    _, _, _, _, power, _, _, _ = periodogram(x, fs)
    power[0] = 0
    band = overlap_weights(len(x), fs, (0, 1, 3, 6, fs/2)) @ power
    return {"peak": x.max(axis=0), "std": x.std(axis=0),
            "p95_abs_step": np.quantile(np.abs(np.diff(x, axis=0)), .95, axis=0),
            **{f"band_{k}": band[i] for i, k in enumerate(("0_1", "1_3", "3_6", "6_nyquist"))}}


def csv_file(name, records):
    import csv
    with (OUT / name).open("w", newline="", encoding="utf-8") as file:
        output = csv.DictWriter(file, fieldnames=list(records[0]))
        output.writeheader()
        output.writerows(records)


def run_baseline():
    fs_ref = SETTINGS["illustrative_sample_rate_hz"]
    numerical = check_baseline(fs_ref)
    meta, development, examples, fingerprints = load_development()
    fs_values = {k: 1/float(Fraction(meta[k]["pts_time_base"]) * int(meta[k]["pts_step_ticks"])) for k in development}
    delay = (max(MA)-1)//2
    results, raw_results = [], []
    for key, trial in development.items():
        x = trial[:, 1:]
        fs = fs_values[key]
        label, specimen = meta[key]["ground_truth"], meta[key]["specimen_type"]
        ids = {"video_id": key, "class": label, "specimen_type": specimen}
        raw_results.append({**ids, **{f"{name}_mean": float(np.mean(x[:, j])) for j, name in enumerate(FEATURES)}})
        raw = stats(x[delay:-delay], fs)
        for length in MA:
            h = moving_average(length)
            before, after = stable_center_pairs(x, h, delay)
            assert len(before) == len(after) == len(x)-2*delay
            filtered = stats(after, fs)
            for j, feature in enumerate(FEATURES):
                row = {**ids, "feature": feature, "taps": length, "sampling_hz": fs,
                       "delay_seconds": (length-1)/(2*fs), "first_valid_output_frame": length-1,
                       "own_full_support_frames": len(x)-length+1, "matched_analysis_frames": len(before)}
                for name in raw:
                    a, b = float(raw[name][j]), float(filtered[name][j])
                    row.update({f"raw_{name}": a, f"filtered_{name}": b,
                                f"{name}_retained": b/a if a > POWER_FLOOR else None})
                results.append(row)
    assert len(results) == 608*len(MA)*len(FEATURES)
    groups = defaultdict(list)
    for row in results:
        groups[(row["class"], row["feature"], row["taps"])].append(row)
    summary = [{"class": cls, "feature": feature, "taps": taps, "n_trials": len(values),
                **{k: v for name in ("peak", "std", "p95_abs_step", "band_0_1", "band_1_3", "band_3_6", "band_6_nyquist")
                   for k, v in distribution(values, name+"_retained").items()}}
               for (cls, feature, taps), values in groups.items()]
    timing = []
    for length in sorted(set(MA + SETTINGS["student_bank_lengths"])):
        timing.append({"taps": length, "order": length-1, "delay_samples": (length-1)//2,
                       "delay_min_seconds": (length-1)/(2*max(fs_values.values())),
                       "delay_max_seconds": (length-1)/(2*min(fs_values.values())),
                       "first_full_support_time_min_seconds": (length-1)/max(fs_values.values()),
                       "first_full_support_time_max_seconds": (length-1)/min(fs_values.values()),
                       "stable_frames_min": min(len(x)-length+1 for x in development.values()),
                       "stable_frames_max": max(len(x)-length+1 for x in development.values()),
                       "ma_first_null_hz_at_reference_fs": fs_ref/length if length in MA else None})
    OUT.mkdir(parents=True, exist_ok=True)
    csv_file("moving_average_coefficients.csv", [{"taps": length, "k": k, "coefficient": h}
             for length in MA for k, h in enumerate(moving_average(length))])
    csv_file("moving_average_trial_metrics.csv", results)
    csv_file("moving_average_summary.csv", summary)
    csv_file("raw_roi_candidate_means.csv", raw_results)
    csv_file("candidate_support_and_delay.csv", timing)
    (OUT / "numerical_validation.json").write_text(json.dumps({
        **numerical, **fingerprints, "development_trials": len(development), "rows": len(results),
        "advanced_design_status": "pending student coefficients", "filter_settings": SETTINGS,
    }, indent=2)+"\n", encoding="utf-8")
    draw_baseline(development, examples, fs_values, moving_average, causal, response, timing, OUT, SETTINGS)
    print(f"Baseline diagnostics: {len(development)} development trials, {len(results)} ROI-length rows.")


def check_submitted_bank():
    from diagnostics.phase3b.student_bank import design
    fs = SETTINGS["illustrative_sample_rate_hz"]
    lo, hi = SETTINGS["candidate_bank_boundaries_hz"]
    taps_by_length = [(m, np.asarray(design(m, fs, lo, hi))) for m in SETTINGS["student_bank_lengths"]]
    # Check the specified taper independently: complementarity alone also passes for Hann.
    for length, bank in taps_by_length:
        k = np.arange(length)
        center = (length-1)//2
        m = k-center
        for cutoff, actual in ((lo, bank[0]), (hi, bank[0]+bank[1])):
            angular = 2*np.pi*cutoff/fs
            ideal = np.full(length, angular/np.pi)
            ideal[m != 0] = np.sin(angular*m[m != 0])/(np.pi*m[m != 0])
            tapered = ideal*(.54-.46*np.cos(2*np.pi*k/(length-1)))
            assert np.allclose(actual, tapered/tapered.sum(), atol=1e-13, rtol=1e-12)
    audit = json.loads((OUT.parent / "frequency_analysis" / "analysis_audit.json").read_text(encoding="utf-8"))
    actual_limits = audit["sorted_sample_rate_range_hz"]
    validation = {str(fs): {str(m): validate_student_bank(taps, m, fs) for m, taps in taps_by_length}}
    for rate in actual_limits:
        validation[str(rate)] = {str(m): validate_student_bank(design(m, rate, lo, hi), m, rate)
                                 for m in SETTINGS["student_bank_lengths"]}
    OUT.mkdir(parents=True, exist_ok=True)
    csv_file("student_bank_coefficients_reference_fs.csv",
             [{"taps": m, "band": band, "k": k, "coefficient": h}
              for m, bank in taps_by_length for band, channel in zip(("low", "mid", "high"), bank)
              for k, h in enumerate(channel)])
    (OUT / "student_bank_validation_reference_fs.json").write_text(json.dumps(validation, indent=2)+"\n", encoding="utf-8")
    draw_bank_response(taps_by_length, fs, response, OUT)
    draw_bank_phase([(m, taps) for m, taps in taps_by_length if m in (21, 31)], fs, response, OUT)
    print("Student bank validation passed at the reference sample rate.")


def student_bank_trial_table():
    from diagnostics.phase3b.student_bank import design
    lengths = SETTINGS["student_bank_lengths"]
    low, high = SETTINGS["candidate_bank_boundaries_hz"]
    design(lengths[0], SETTINGS["illustrative_sample_rate_hz"], low, high)
    meta, development, examples, fingerprints = load_development()
    common_delay = (max(lengths)-1)//2
    cache, rows, examples_by_type = {}, [], []
    max_reconstruction_error = 0.
    ma_length = SETTINGS["display_example_length"]
    for key, values in development.items():
        info = meta[key]
        fs = 1/float(Fraction(info["pts_time_base"]) * int(info["pts_step_ticks"]))
        x = values[:, 1:]
        raw = x[common_delay:-common_delay]
        ma = stable_center_pairs(x, moving_average(ma_length), common_delay)[1]
        raw_peaks, ma_peaks = raw.max(axis=0), ma.max(axis=0)
        raw_step = np.quantile(np.abs(np.diff(raw, axis=0)), .95, axis=0)
        ma_step = np.quantile(np.abs(np.diff(ma, axis=0)), .95, axis=0)
        _, _, _, _, native, _, _, _ = periodogram(raw, fs)
        native[0] = 0
        fft_bands = overlap_weights(len(raw), fs, (0, low, high, fs/2)) @ native
        w2 = np.hanning(len(raw)+1)[:-1]**2
        for length in lengths:
            if (fs, length) not in cache:
                bank = np.asarray(design(length, fs, low, high))
                validate_student_bank(bank, length, fs)
                cache[fs, length] = bank
            y = np.stack([stable_center_pairs(x, h, common_delay)[1] for h in cache[fs, length]])
            err = float(np.max(np.abs(y.sum(axis=0)-raw)))
            assert err < 1e-10
            max_reconstruction_error = max(max_reconstruction_error, err)
            centered = y-y.mean(axis=1, keepdims=True)
            energy = np.sum(w2[None, :, None]*centered**2, axis=1)/w2.sum()
            lp_peaks = y[0].max(axis=0)
            lp_step = np.quantile(np.abs(np.diff(y[0], axis=0)), .95, axis=0)
            for j, feature in enumerate(FEATURES):
                total = energy[:, j].sum()
                row = {"video_id": key, "class": info["ground_truth"], "specimen_type": info["specimen_type"],
                       "taps": length, "feature": feature, "sampling_hz": fs, "matched_frames": len(raw),
                       "group_delay_seconds": (length-1)/(2*fs), "original_mean": float(x[:, j].mean()),
                       "ma_reference_taps": ma_length, "matched_raw_peak": raw_peaks[j],
                       "matched_ma_peak": ma_peaks[j], "matched_fir_low_peak": lp_peaks[j],
                       "matched_raw_p95_step": raw_step[j], "matched_ma_p95_step": ma_step[j],
                       "matched_fir_low_p95_step": lp_step[j]}
                for i, band in enumerate(("low", "mid", "high")):
                    row[f"fir_{band}_energy"] = energy[i, j]
                    row[f"fir_{band}_share_of_channel_energy"] = energy[i, j]/total if total > POWER_FLOOR else None
                    row[f"fft_{band}_power"] = fft_bands[i, j]
                    row[f"fir_to_fft_{band}_ratio"] = energy[i, j]/fft_bands[i, j] if fft_bands[i, j] > POWER_FLOOR else None
                row["fir_high_to_low"] = energy[2, j]/energy[0, j] if energy[0, j] > POWER_FLOOR else None
                for prefix in ("ma", "fir_low"):
                    for suffix in ("peak", "p95_step"):
                        denom = row[f"matched_raw_{suffix}"]
                        row[f"{prefix}_{suffix}_retained"] = row[f"matched_{prefix}_{suffix}"]/denom if denom > POWER_FLOOR else None
                rows.append(row)
            kind = info["specimen_type"]
            if length in (21, 31) and kind in ("CR2032", "Quarter", "Empty") and key == examples[kind]["example_video_id"]:
                examples_by_type.append((kind, key, length, fs, values[:, 0], x[:, 3],
                                         np.stack([causal(x[:, 3], h) for h in cache[fs, length]])))
    OUT.mkdir(parents=True, exist_ok=True)
    csv_file("student_bank_trial_diagnostics.csv", rows)
    grouped = defaultdict(list)
    for r in rows:
        for level in ("class", "specimen_type"):
            grouped[level, r[level], r["feature"], r["taps"]].append(r)
    metrics = ("original_mean", "fir_high_to_low", "ma_peak_retained", "ma_p95_step_retained",
               "fir_low_peak_retained", "fir_low_p95_step_retained",
               *(pattern.format(b) for pattern in ("fir_{}_energy", "fir_{}_share_of_channel_energy",
                  "fft_{}_power", "fir_to_fft_{}_ratio") for b in ("low", "mid", "high")))
    csv_file("student_bank_summary.csv",
             [{"group_level": level, "group": name, "feature": feature, "taps": m, "n_trials": len(group),
               **{k: v for metric in metrics for k, v in distribution(group, metric).items()}}
              for (level, name, feature, m), group in sorted(grouped.items())])
    csv_file("student_bank_coefficients_actual_fs.csv",
             [{"sampling_hz": fs, "taps": length, "band": band, "k": k, "coefficient": v}
              for (fs, length), taps in sorted(cache.items())
              for band, h in zip(("low", "mid", "high"), taps) for k, v in enumerate(h)])
    (OUT / "student_bank_development_validation.json").write_text(json.dumps({
        **fingerprints, "trials": len(development), "rows": len(rows), "unique_rate_length_pairs": len(cache),
        "max_aligned_reconstruction_error": max_reconstruction_error,
    }, indent=2)+"\n", encoding="utf-8")
    draw_bank_comparison(rows, lengths, OUT)
    draw_bank_examples(examples_by_type, OUT)
    print(f"Student bank diagnostics: {len(rows)} development trial-feature-length rows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("baseline", "check-student-bank", "student-bank-trials"))
    args = parser.parse_args()
    if args.action == "baseline":
        run_baseline()
    else:
        try:
            if args.action == "check-student-bank":
                check_submitted_bank()
            else:
                student_bank_trial_table()
        except NotImplementedError as error:
            parser.exit(2, f"Student design pending: {error}\n")


if __name__ == "__main__":
    main()
