"""Render final descriptive diagnostics from the recorded, single-pass predictions."""

import csv

import numpy as np

from diagnostics.phase3a.run import TYPES, rows
from diagnostics.phase4a.validation import metrics, sweep
from diagnostics.phase4a1.run import OUT as ABLATION
from diagnostics.phase4b.run import OUT


COMPARISONS = (("M0", "M2-5", "Moving average"),
               ("M2-5", "M3-21", "Filter-bank pipeline"),
               ("M0", "N0", "Joint spatial features"),
               ("N0", "N1", "Relative activity"),
               ("N1", "N2", "FIR mid-band share"))


def write_csv(name, records):
    with (OUT/name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def report(frozen, output):
    names = frozen["method_order"]
    trials = output["test_trial_features"]
    ids = [r["video_id"] for r in trials]
    assert len(ids) == len(set(ids)) == frozen["trial_counts"]["test"]
    labels = np.array([r["class"] for r in trials])
    types = np.array([r["specimen_type"] for r in trials])
    previous = {r["method"]: r for r in rows(ABLATION/"classification_comparison.csv")}
    predictions = output["predictions"]
    results, curves, calls, all_scores = {}, {}, {}, {}
    by_specimen, confusions, timing = [], [], []
    fs = np.array([r["sample_rate_hz"] for r in trials])
    for name in names:
        records = [r for r in predictions if r["method"] == name]
        assert [r["video_id"] for r in records] == ids
        assert [r["class"] for r in records] == labels.tolist()
        scores = np.asarray([r["score"] for r in records])
        all_scores[name] = scores
        threshold = frozen["models"][name]["threshold"]
        calls[name] = np.array([bool(r["predict_battery"]) for r in records])
        assert all(r["threshold"] == threshold for r in records)
        assert np.array_equal(calls[name], scores >= threshold)
        results[name] = metrics(labels, calls[name], scores)
        curves[name] = sweep(labels, scores)
        for kind in TYPES:
            mask = types == kind
            positive = labels[mask][0] == "Battery"
            called = int(calls[name][mask].sum())
            count = int(mask.sum())
            errors = count-called if positive else called
            by_specimen.append({"method": name, "specimen_type": kind, "n": count,
                                "predicted_battery": called, "predicted_negative": count-called,
                                "error_type": "FN" if positive else "FP", "error_count": errors,
                                "error_rate": errors/count})
        for kind in ("Battery", "Coin", "Empty"):
            mask = labels == kind
            called = int(calls[name][mask].sum())
            count = int(mask.sum())
            confusions.append({"method": name, "physical_class": kind, "n": count,
                               "predicted_negative": count-called, "predicted_battery": called,
                               "errors": count-called if kind == "Battery" else called})
        length = frozen["models"][name]["filter_length"]
        delay = (length-1)//2 if length else None
        timing.append({"method": name, "fir_taps": length if length else None, "group_delay_frames": delay,
                       "min_group_delay_s": float(np.min(delay/fs)) if length else None,
                       "median_group_delay_s": float(np.median(delay/fs)) if length else None,
                       "max_group_delay_s": float(np.max(delay/fs)) if length else None,
                       "matched_frames_min": min(r["matched_frames"] for r in trials),
                       "matched_frames_max": max(r["matched_frames"] for r in trials),
                       "median_clip_duration_s": float(np.median([r["clip_duration_s"] for r in trials])),
                       "physical_detection_latency_s": None})

    base = results["M0"]
    goal = frozen["success_criteria"]
    comparisons, goals, metrics_table = [], [], []
    for name, result in results.items():
        ref_rate = base["coin_fpr"]
        drop = (ref_rate-result["coin_fpr"])/ref_rate if ref_rate else None
        recall_delta = 100*(result["recall"]-base["recall"])
        f1_delta = result["f1"]-base["f1"]
        empty_delta = 100*(result["empty_fpr"]-base["empty_fpr"])
        coin_met = drop >= goal["coin_fpr_relative_reduction"] if drop is not None else None
        recall_met = recall_delta >= -goal["max_recall_drop_pp"]-1e-10
        f1_met = f1_delta > 0
        secondary_met = empty_delta < 0
        goals.append({"method": name, "coin_fpr_delta_pp": 100*(result["coin_fpr"]-ref_rate),
                      "coin_fpr_relative_reduction": drop, "recall_delta_pp": recall_delta,
                      "f1_delta": f1_delta, "empty_fpr_delta_pp": empty_delta, "coin_goal_met": coin_met,
                      "recall_goal_met": recall_met, "f1_goal_met": f1_met, "empty_goal_met": secondary_met,
                      "all_primary_goals_met": bool(coin_met and recall_met and f1_met),
                      "all_goals_including_empty_met": bool(coin_met and recall_met and f1_met and secondary_met)})
        metrics_table.append({"method": name, "primary_candidate": name == frozen["primary_candidate"],
                              "threshold": frozen["models"][name]["threshold"], **result})
        comparisons.append({"method": name, "evaluation": "Development nested OOF",
                            **{key: type(value)(previous[name][key]) for key, value in result.items()}})
        comparisons.append({"method": name, "evaluation": "Held-out frozen threshold", **result})

    ablation = []
    for left, right, contrast in COMPARISONS:
        a, b = results[left], results[right]
        row = {"reference": left, "candidate": right, "contrast": contrast,
               **{f"{key}_delta_pp": 100*(b[key]-a[key]) for key in ("coin_fpr", "empty_fpr", "recall", "f1")}}
        for kind in ("Coin", "Empty", "Battery", "Quarter"):
            mask = types == kind if kind == "Quarter" else labels == kind
            is_battery = kind == "Battery"
            before, after = calls[left][mask] != is_battery, calls[right][mask] != is_battery
            row[f"{kind.lower()}_errors_removed"] = int(np.count_nonzero(before & ~after))
            row[f"{kind.lower()}_errors_added"] = int(np.count_nonzero(~before & after))
        ablation.append(row)
    quarter = [{"video_id": trial["video_id"], "inferred_recording_group": trial["inferred_recording_group"],
                **{f"{m}_fp": int(calls[m][i]) for m in names},
                **{f"{m}_score": all_scores[m][i] for m in names}}
               for i, trial in enumerate(trials) if trial["specimen_type"] == "Quarter"]
    cases = output["failure_examples"]
    for filename, records in (
            ("final_test_predictions.csv", predictions), ("final_metrics.csv", metrics_table),
            ("confusion_matrices.csv", confusions), ("specimen_metrics.csv", by_specimen),
            ("development_vs_test.csv", comparisons), ("success_criteria.csv", goals),
            ("ablation_comparison.csv", ablation), ("timing_summary.csv", timing),
            ("held_out_trial_features.csv", trials), ("quarter_error_cases.csv", quarter),
            ("representative_failure_cases.csv", [{key: r.get(key) for key in
                ("group", "available_errors", "video_id", "class", "specimen_type", "score", "threshold",
                 "predict_battery")} for r in cases])):
        write_csv(filename, records)
    from diagnostics.phase4b.figures import make_figures
    make_figures(OUT, names, results, previous, curves, confusions, ablation, cases)
