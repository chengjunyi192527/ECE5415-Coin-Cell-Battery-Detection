"""Matched whole-trial descriptors from frozen development feature sequences."""

from fractions import Fraction
from functools import lru_cache

import numpy as np

from diagnostics.phase3a.run import FEATURES, POWER_FLOOR, overlap_weights, periodogram
from diagnostics.phase3b.run import moving_average, stable_center_pairs, validate_student_bank
from diagnostics.phase3b.student_bank import design


@lru_cache(maxsize=None)
def bank(length, fs, edges):
    taps = np.asarray(design(length, fs, *edges))
    validate_student_bank(taps, length, fs)
    return taps


def trial_features(samples, meta, config):
    # Battery and Gap rectangles are disjoint. The contrast is a signed difference.
    columns = [1 + FEATURES.index(k) for k in ("battery_cool_chroma", "gap_cool_chroma")]
    x = samples[:, columns]
    fs = float(1/(Fraction(meta["pts_time_base"])*int(meta["pts_step_ticks"])))
    edges = tuple(config["bank_edges_hz"])
    max_delay = (max(config["bank_lengths"])-1)//2
    raw = x[max_delay:-max_delay]
    if len(raw) < 24:
        raise ValueError("Insufficient common full-support samples.")
    data = {"raw_battery_mean": raw[:, 0].mean(), "raw_battery_peak": raw[:, 0].max(),
            "battery_gap_mean_difference": (raw[:, 0]-raw[:, 1]).mean(),
            "matched_frames": len(raw), "sample_rate_hz": fs,
            "documentary_full_trial_battery_mean": x[:, 0].mean(),
            "documentary_full_trial_battery_peak": x[:, 0].max()}
    for m in config["moving_average_lengths"]:
        y = stable_center_pairs(x[:, :1], moving_average(m), max_delay)[1][:, 0]
        data.update({f"ma{m}_mean": y.mean(), f"ma{m}_peak": y.max()})
    w2 = np.hanning(len(raw)+1)[:-1]**2
    for m in config["bank_lengths"]:
        filtered = np.stack([stable_center_pairs(x[:, :1], h, max_delay)[1][:, 0]
                             for h in bank(m, fs, edges)])
        assert np.allclose(filtered.sum(axis=0), raw[:, 0], atol=1e-10, rtol=0)
        centered = filtered-filtered.mean(axis=1, keepdims=True)
        energy = (centered**2 @ w2)/w2.sum()
        data.update({f"bank{m}_mid_share": energy[1]/energy.sum() if energy.sum() > POWER_FLOOR else 0.,
                     f"bank{m}_low_energy": energy[0],
                     f"bank{m}_high_low": energy[2]/energy[0] if energy[0] > POWER_FLOOR else 0.,
                     f"bank{m}_near_zero_total": int(energy.sum() <= POWER_FLOOR),
                     f"bank{m}_near_zero_low": int(energy[0] <= POWER_FLOOR)})
    _, _, _, _, power, _, _, _ = periodogram(raw[:, :1], fs)
    power[0] = 0
    weights = overlap_weights(len(raw), fs, (0, *edges, fs/2))
    bands = (weights @ power).ravel()
    data["fft_mid_share"] = bands[1]/bands.sum() if bands.sum() > POWER_FLOOR else 0.
    data["fft_near_zero_total"] = int(bands.sum() <= POWER_FLOOR)
    assert np.isfinite(list(data.values())).all()
    return data


def method_specs(config):
    raw = ("raw_battery_mean", "raw_battery_peak")
    spatial = (*raw, "battery_gap_mean_difference")
    specs = {"M0": {"inputs": raw}, "M1": {"inputs": spatial},
             "M4": {"inputs": (*spatial, "fft_mid_share")}}
    for m in config["moving_average_lengths"]:
        ma = (f"ma{m}_mean", f"ma{m}_peak")
        specs[f"M2-{m}"] = {"inputs": ma, "taps": m}
        specs[f"M2S-{m}"] = {"inputs": (*spatial, *ma), "taps": m}
    for m in config["bank_lengths"]:
        specs[f"M3-{m}"] = {"inputs": (*spatial, f"bank{m}_mid_share"), "taps": m}
    m = config["ablation_taps"]
    specs["M3+low"] = {"inputs": (*specs[f"M3-{m}"]["inputs"], f"bank{m}_low_energy"), "taps": m}
    specs["M3+high_low"] = {"inputs": (*specs[f"M3-{m}"]["inputs"], f"bank{m}_high_low"), "taps": m}
    families = {"M0": ["M0"], "M1": ["M1"], "M2": [f"M2-{m}" for m in config["moving_average_lengths"]],
                "M2S": [f"M2S-{m}" for m in config["moving_average_lengths"]],
                "M3": [f"M3-{m}" for m in config["bank_lengths"]], "M4": ["M4"]}
    return specs, families
