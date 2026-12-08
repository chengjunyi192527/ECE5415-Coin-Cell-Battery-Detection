"""Freeze development fits, then score the locked test set once."""

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from diagnostics.phase3a.run import DATA, FEATURES, POWER_FLOOR, ROOT, digest, load_development, rows
from diagnostics.phase3b.run import moving_average, stable_center_pairs
from diagnostics.phase3b.student_bank import design
from diagnostics.phase4a.run import HERE as PHASE4A, OUT as HISTORY, folds_for, serial
from diagnostics.phase4a.validation import fit_logistic, score, self_check, tune
from diagnostics.phase4a1.run import EPSILON, OUT as ABLATION

OUT = HISTORY.parent / "final_test"
LOCK = OUT / "frozen_model_configurations.json"
HASH = OUT / "freeze.sha256"
TEST = OUT / "test_evaluation.json"
METHODS = ("M0", "M2-5", "M3-21", "N0", "N1", "N2")
SIGNALS = ("coin_warm_chroma", "battery_cool_chroma", "gap_cool_chroma")
CENTERS = 15
BANK_TAPS = 21
MA_TAPS = 5


def write_once(path, data):
    content = json.dumps(data, default=serial, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)


def sampling_clock(meta):
    return 1/(Fraction(meta["pts_time_base"])*int(meta["pts_step_ticks"]))


def descriptors(values, clock, filters):
    """Compute the frozen raw, spatial, MA and FIR features from one clip."""
    c, b, g = values[CENTERS:-CENTERS].T
    ma = stable_center_pairs(values[:, 1:2], filters["moving_average_5"]["coefficients"], CENTERS)[1][:, 0]
    bank = filters["hamming_bank_21"]["coefficients_by_sampling_rate_hz"][str(clock)]
    filtered = np.stack([stable_center_pairs(values[:, 1:2], taps, CENTERS)[1][:, 0] for taps in bank])
    assert np.allclose(filtered.sum(axis=0), b, rtol=0, atol=1e-10)
    centered = filtered-filtered.mean(axis=1, keepdims=True)
    weight = np.hanning(len(b)+1)[:-1]**2
    energy = (centered**2 @ weight)/weight.sum()
    means = b.mean(), c.mean()
    return {"raw_battery_mean": means[0], "raw_battery_peak": b.max(), "battery_gap_mean_difference": (b-g).mean(),
            "coin_warm_mean": means[1], "coin_warm_peak": c.max(), "ma5_mean": ma.mean(), "ma5_peak": ma.max(),
            "battery_relative_activity": means[0]/(sum(means)+EPSILON),
            "bank21_mid_share": energy[1]/energy.sum() if energy.sum() > POWER_FLOOR else 0.,
            "bank21_near_zero_total": int(energy.sum() <= POWER_FLOOR), "matched_frames": len(b)}


def integrity_paths():
    return (DATA/"dataset_split.csv", DATA/"feature_config.json", DATA/"feature_definitions.md",
            DATA/"trial_metadata.csv", DATA/"features.csv", HISTORY/"validation_folds.csv", ABLATION/"model_configurations.json",
            ABLATION/"classification_comparison.csv", Path(__file__).resolve(),
            ROOT/"diagnostics/phase3b/student_bank.py", ROOT/"diagnostics/phase3b/run.py",
            ROOT/"diagnostics/phase4a/validation.py", PHASE4A/"config.json", ROOT/"diagnostics/phase4a1/run.py")


def freeze():
    if any(path.exists() for path in (LOCK, HASH, TEST)):
        raise FileExistsError("A Phase 4B freeze or evaluation already exists.")
    self_check()
    saved = json.loads((ABLATION/"model_configurations.json").read_text(encoding="utf-8"))
    cfg = json.loads((PHASE4A/"config.json").read_text(encoding="utf-8"))
    assert saved["experiment"] == cfg
    development, frames, _, fingerprints = load_development()
    assert all(saved[k] == v for k, v in fingerprints.items())
    assert saved["phase4a_folds_sha256"] == digest(HISTORY/"validation_folds.csv")
    fold_rows = list(rows(HISTORY/"validation_folds.csv"))
    ids = [r["video_id"] for r in fold_rows]
    assert len(ids) == len(set(ids)) == 608 and set(ids) == set(frames)
    labels = np.array([development[k]["ground_truth"] for k in ids])
    groups = np.array([development[k][cfg["group_column"]] for k in ids])
    folds, _ = folds_for(labels, groups, cfg)
    assert folds.tolist() == [int(r["outer_fold"]) for r in fold_rows]
    edges = cfg["bank_edges_hz"]
    assert CENTERS == (max(cfg["bank_lengths"])-1)//2

    # Use only technical timing fields to enumerate frozen coefficient tables.
    # Neither held-out signal values nor labels enter calibration.
    clocks = sorted({sampling_clock(r) for r in rows(DATA/"trial_metadata.csv")})
    filters = {
        "moving_average_5": {"length": MA_TAPS, "group_delay_samples": 2,
                             "coefficients": moving_average(MA_TAPS).tolist()},
        "hamming_bank_21": {"length": BANK_TAPS, "group_delay_samples": 10, "boundaries_hz": edges,
                            "channel_order": ["low", "mid", "high"], "used_feature_channel": "mid",
                            "construction": "Unity-DC Hamming-windowed sinc prototypes P1 and P3; "
                            "bank [P1, P3-P1, delayed impulse-P3], causal with common center.",
                            "coefficients_by_sampling_rate_hz": {
                                str(fs): np.asarray(design(BANK_TAPS, float(fs), *edges)).tolist() for fs in clocks}}}
    for channels in filters["hamming_bank_21"]["coefficients_by_sampling_rate_hz"].values():
        taps = np.asarray(channels)
        delta = np.zeros(BANK_TAPS)
        delta[BANK_TAPS//2] = 1
        np.testing.assert_allclose(taps.sum(axis=0), delta, rtol=0, atol=1e-12)
        np.testing.assert_allclose(taps, taps[:, ::-1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(taps.sum(axis=1), [1, 0, 0], rtol=0, atol=1e-12)
    columns = [1+FEATURES.index(k) for k in SIGNALS]
    features = [descriptors(frames[k][:, columns], sampling_clock(development[k]), filters) for k in ids]
    previous = {r["video_id"]: r for r in rows(ABLATION/"development_trial_features.csv")}
    assert set(previous) == set(ids)
    for key, values in zip(ids, features):
        for name, value in values.items():
            np.testing.assert_allclose(value, float(previous[key][name]), rtol=1e-12, atol=1e-14)
    full_fits = {}
    for method in METHODS:
        prior = saved["development_candidate_fits"][method]
        x = np.array([[r[k] for k in prior["inputs"]] for r in features])
        tap_count = {"M2-5": 5, "M3-21": 21, "N2": 21}.get(method, 0)
        selected, _ = tune(x, labels, folds, cfg["regularization_c"], cfg["inner_target_battery_recall"], tap_count)
        assert selected["c"] == prior["c"]
        np.testing.assert_allclose(selected["inner"]["threshold"], prior["threshold"], rtol=0, atol=1e-12)
        fit = fit_logistic(x, (labels == "Battery").astype(float), prior["c"])
        for key, value in fit.items():
            np.testing.assert_allclose(value, prior["fit_all_development"][key], rtol=1e-12, atol=1e-12)
        full_fits[method] = {"inputs": prior["inputs"], "c": prior["c"], "threshold": prior["threshold"],
                             "has_filter": tap_count != 0, "filter_length": tap_count,
                             "calibration_operating_point": prior["training_oof_operating_point"],
                             "fit_all_development": fit}
    payload = {"protocol_version": "phase4b-v1", "method_order": METHODS, "primary_candidate": "N1",
               "positive_class": "Battery", "negative_classes": ["Coin", "Empty"],
               "trial_counts": {"development": 608, "test": 196}, "trial_unit": "One complete video",
               "development_refit_count": len(ids), "filters": filters, "models": full_fits,
               "classifier": "L2 logistic regression on standardized inputs, unpenalized intercept",
               "scaler": "Per column training mean and population standard deviation. Replace scales <1e-12 by 1.",
               "calibration": {"protocol": "Three previously grouped development OOF folds. Each subfit uses "
                               "only its training rows. Then refit on all 608 development trials.",
                               "c_candidates": cfg["regularization_c"],
                               "recall_target": cfg["inner_target_battery_recall"],
                               "selection_rule": cfg["decision_rule"],
                               "threshold_application": "Battery when score >= saved development cutoff."},
               "definitions": {"signals": SIGNALS, "matched_support": "15 <= n < N-15", "relative_epsilon": EPSILON,
                               "energy_floor": POWER_FLOOR, "fir_energy":
                               "Mean-remove each aligned channel then use periodic Hann-squared weighted mean square.",
                               "mid_share": "Mid energy divided by summed low, mid and high channel energy.",
                               "raw": "Means and peaks on the common source centers; signed mean Battery-minus-Gap.",
                               "alignment": "Causal FIR at n+D using observed samples, D=(L-1)/2.",
                               "sampling_rate": "Exact reciprocal of the encoded PTS increment in seconds."},
               "evaluation_metrics": ["coin_fpr", "empty_fpr", "recall", "precision", "f1", "accuracy", "roc_auc",
                                      "average_precision", "TP", "FP", "TN", "FN", "per_class_and_specimen_counts"],
               "roc_pr_policy": "Post-hoc descriptive sweeps. The sole primary operating point uses the frozen cutoff.",
               "success_criteria": {**cfg["success_criteria"], "empty_fpr_reduction_secondary": True,
                                    "reference": "M0", "undefined_relative_drop_when_reference_coin_fpr_zero": True},
               "failure_examples": {"subgroups": ["Quarter", "Empty", "Battery"],
                                    "model": "N1",
                                    "rule": "Within each requested error subgroup choose the absolute score margin "
                                    "closest to that subgroup's median error margin; break ties by video ID."},
               "fingerprints": fingerprints,
               "files_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in integrity_paths()}}
    OUT.mkdir(parents=True, exist_ok=True)
    write_once(LOCK, payload)
    with HASH.open("x", encoding="ascii") as stream:
        stream.write(f"{digest(LOCK)}  {LOCK.name}\n")
    print("Frozen", ", ".join(METHODS), "| N1 primary | SHA-256:", digest(LOCK))


def load_lock():
    if digest(LOCK) != HASH.read_text(encoding="ascii").split()[0]:
        raise ValueError("Frozen configuration SHA-256 mismatch.")
    frozen = json.loads(LOCK.read_text(encoding="utf-8"))
    for name, checksum in frozen["files_sha256"].items():
        if digest(ROOT/name) != checksum:
            raise ValueError(f"Frozen input changed: {name}")
    return frozen


def held_out(frozen):
    allowed = {r["video_id"]: r for r in rows(DATA/"dataset_split.csv") if r["split"] == "test"}
    meta = {r["video_id"]: r for r in rows(DATA/"trial_metadata.csv") if r["video_id"] in allowed}
    assert len(allowed) == frozen["trial_counts"]["test"] and set(meta) == set(allowed)
    assert all(all(meta[k][field] == value for field, value in row.items()) for k, row in allowed.items())
    read = defaultdict(list)
    for row in rows(DATA/"features.csv"):
        key = row["video_id"]
        if key not in allowed:
            continue
        assert row["split"] == "test" and int(row["frame_index"]) == len(read[key])
        read[key].append((float(row["timestamp_seconds"]), *(float(row[c]) for c in SIGNALS)))
    assert set(read) == set(allowed) and sum(map(len, read.values())) == 32053
    signals = {key: np.asarray(v) for key, v in read.items()}
    for key, values in signals.items():
        m = meta[key]
        fs = sampling_clock(m)
        assert m["feature_config_id"] == frozen["fingerprints"]["feature_config_id"]
        assert len(values) == int(m["decoded_frame_count"]) and 131 <= len(values)-2*CENTERS <= 135
        assert np.isfinite(values).all() and ((values[:, 1:] >= 0) & (values[:, 1:] <= 1)).all()
        np.testing.assert_allclose(values[:, 0], np.arange(len(values))/float(fs), rtol=0, atol=5.01e-10)
    return meta, signals


def evaluate():
    if TEST.exists():
        raise FileExistsError("The sealed evaluation exists. Run the report command to reproduce the tables and figures.")
    frozen = load_lock()
    meta, signals = held_out(frozen)
    ids = sorted(meta)
    trials = []
    for key in ids:
        m = meta[key]
        fs = sampling_clock(m)
        features = descriptors(signals[key][:, 1:], fs, frozen["filters"])
        assert np.isfinite(list(features.values())).all()
        trials.append({"video_id": key, "class": m["ground_truth"], "specimen_type": m["specimen_type"],
                       "inferred_recording_group": m["inferred_recording_group"], "split_block_id": m["split_block_id"],
                       "sample_rate_hz": float(fs), "sampling_clock_hz": str(fs),
                       "clip_duration_s": float(m["clip_duration_seconds"]),
                       "last_stored_frame_s": float(signals[key][-1, 0]), **features})
    predictions = []
    for name in frozen["method_order"]:
        cfg = frozen["models"][name]
        matrix = np.asarray([[r[k] for k in cfg["inputs"]] for r in trials])
        scores = score(cfg["fit_all_development"], matrix)
        assert np.isfinite(scores).all()
        threshold = cfg["threshold"]
        predictions.extend({"method": name, "video_id": trial["video_id"], "class": trial["class"],
                            "specimen_type": trial["specimen_type"], "score": float(value),
                            "threshold": threshold, "predict_battery": int(value >= threshold)}
                           for trial, value in zip(trials, scores))
    examples = []
    primary = [r for r in predictions if r["method"] == frozen["primary_candidate"]]
    for group in frozen["failure_examples"]["subgroups"]:
        candidates = [r for r in primary if ((r["specimen_type"] == group and r["predict_battery"] == 1)
                      if group != "Battery" else (r["class"] == "Battery" and r["predict_battery"] == 0))]
        if not candidates:
            examples.append({"group": group, "available_errors": 0})
            continue
        margins = [abs(r["score"]-r["threshold"]) for r in candidates]
        middle = np.median(margins)
        i = min(range(len(candidates)), key=lambda i: (abs(margins[i]-middle), candidates[i]["video_id"]))
        chosen = candidates[i]
        examples.append({"group": group, "available_errors": len(candidates), **chosen,
                         "time_chroma": signals[chosen["video_id"]]})
    write_once(TEST, {"frozen_config_sha256": digest(LOCK), "predictions": predictions,
                      "test_trial_features": trials, "failure_examples": examples})
    with TEST.with_suffix(".sha256").open("x", encoding="ascii") as stream:
        stream.write(f"{digest(TEST)}  {TEST.name}\n")
    print("Recorded", len(predictions), "scores for", len(trials), "held-out trials.")


def load_evaluation():
    frozen = load_lock()
    if digest(TEST) != TEST.with_suffix(".sha256").read_text(encoding="ascii").split()[0]:
        raise ValueError("Saved evaluation SHA-256 mismatch.")
    output = json.loads(TEST.read_text(encoding="utf-8"))
    if output["frozen_config_sha256"] != digest(LOCK):
        raise ValueError("Evaluation was generated for a different freeze.")
    return frozen, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "evaluate", "report"))
    phase = parser.parse_args().phase
    if phase == "freeze":
        freeze()
    elif phase == "evaluate":
        evaluate()
    else:
        from diagnostics.phase4b.report import report
        report(*load_evaluation())


if __name__ == "__main__":
    main()
