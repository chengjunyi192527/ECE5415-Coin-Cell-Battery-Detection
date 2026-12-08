"""Phase 4A grouped nested diagnostics. No held-out model evaluation path."""

from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from diagnostics.phase3a.run import load_development
from diagnostics.phase4a.features import method_specs, trial_features
from diagnostics.phase4a.validation import (fit_logistic, grouped_folds, metrics, operating_point,
                                            score, self_check, sweep, tune)

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "results" / "classification" / "development"
PRIMARY = ("M0", "M1", "M2", "M2S", "M3", "M4")


def save_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def serial(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj).__name__)


def save_json(name, data):
    (OUT / name).write_text(json.dumps(data, default=serial, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def folds_for(labels, groups, cfg):
    outer = grouped_folds(labels, groups, cfg["outer_folds"])
    inner = {}
    for fold in range(cfg["outer_folds"]):
        tr = outer != fold
        assert not set(groups[~tr]) & set(groups[tr])
        inner[fold] = grouped_folds(labels[tr], groups[tr], cfg["inner_folds"])
    return outer, inner


def main():
    self_check()
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    meta, dev, _, fingerprints = load_development()
    ids = sorted(dev)
    labels = np.asarray([meta[k]["ground_truth"] for k in ids])
    groups = np.asarray([meta[k][cfg["group_column"]] for k in ids])
    specimen = np.asarray([meta[k]["specimen_type"] for k in ids])
    y = (labels == "Battery").astype(float)
    outer, inner = folds_for(labels, groups, cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    fold_data = [{"video_id": key, "class": labels[i], "specimen_type": specimen[i],
                  "inferred_recording_group": groups[i], "outer_fold": int(outer[i])} for i, key in enumerate(ids)]
    for fold, assignments in inner.items():
        full = np.full(len(ids), -1)
        full[outer != fold] = assignments
        for i, row in enumerate(fold_data):
            row[f"inner_fold_for_outer_{fold}"] = int(full[i]) if full[i] >= 0 else ""
    save_csv("validation_folds.csv", fold_data)
    print("Outer folds:", [dict(Counter(labels[outer == f])) for f in range(cfg["outer_folds"])], flush=True)
    start = perf_counter()
    extracted = [trial_features(dev[k], meta[k], cfg) for k in ids]
    feature_seconds = perf_counter()-start
    assert {f["matched_frames"] for f in extracted} <= set(range(131, 136))
    save_csv("development_trial_features.csv", [{**row, **f} for row, f in zip(fold_data, extracted)])
    specs, families = method_specs(cfg)
    actions = {**{k: [k] for k in specs}, **families}
    matrices = {k: np.asarray([[f[name] for name in s["inputs"]] for f in extracted]) for k, s in specs.items()}
    z = {name: np.full(len(ids), np.nan) for name in actions}
    thresholds = {name: np.full(len(ids), np.nan) for name in actions}
    active = {name: np.full(len(ids), "", dtype=object) for name in actions}
    weak = np.zeros(len(ids), dtype=bool)
    subtype_seen = np.zeros(len(ids), dtype=bool)
    selected_by_fold, tuning, fold_metrics = [], [], []
    start = perf_counter()
    for fold in range(cfg["outer_folds"]):
        valid = outer == fold
        train = ~valid
        bat_train = train & (labels == "Battery")
        peak = np.asarray([f["raw_battery_peak"] for f in extracted])
        weak_cut = float(np.quantile(peak[bat_train], .25))
        weak[valid] = (labels[valid] == "Battery") & (peak[valid] <= weak_cut)
        subtype_seen[valid] = np.isin(specimen[valid], specimen[train])
        fits = {}
        for variant, mat in matrices.items():
            fits[variant], choices = tune(mat[train], labels[train], inner[fold], cfg["regularization_c"],
                                          cfg["inner_target_battery_recall"], specs[variant].get("taps", 0))
            for task in choices:
                tuning.append({"scope": f"outer_{fold}_inner_oof", "variant": variant, "c": task["c"],
                               "inner_average_precision": task["inner_ap"], **task["inner"]})
        for name, variants in actions.items():
            chosen = min(variants, key=lambda v: fits[v]["decision_key"])
            f = fits[chosen]
            model = fit_logistic(matrices[chosen][train], y[train], f["c"])
            scores = score(model, matrices[chosen][valid])
            cutoff = f["inner"]["threshold"]
            z[name][valid], thresholds[name][valid], active[name][valid] = scores, cutoff, chosen
            selected_by_fold.append({"outer_fold": fold, "method": name, "variant": chosen,
                                     "c": f["c"], "threshold": cutoff, "weak_battery_peak_cutoff": weak_cut,
                                     "training_trial_count": int(train.sum()), "validation_trial_count": int(valid.sum()),
                                     "inner_oof_operating_point": f["inner"], "inputs": specs[chosen]["inputs"],
                                     "fit_train_only": model})
            fold_metrics.append({"method": name, "outer_fold": fold, "selected_variant": chosen,
                                 **metrics(labels[valid], scores >= cutoff, scores)})
    base = metrics(labels, z["M0"] >= thresholds["M0"], z["M0"])
    metrics_rows, predictions, subgroup, curves, matched_rows = [], [], [], {}, []
    for name, scores in z.items():
        assert np.isfinite(scores).all() and np.isfinite(thresholds[name]).all()
        pred = scores >= thresholds[name]
        m = metrics(labels, pred, scores)
        curves[name] = sweep(labels, scores)
        reduction = (base["coin_fpr"]-m["coin_fpr"])/base["coin_fpr"] if base["coin_fpr"] > 0 else None
        recall_change = 100*(m["recall"]-base["recall"])
        variants_used = sorted(set(active[name].tolist()))
        max_taps = max(specs[v].get("taps", 1) for v in variants_used)
        delay_range = [None, None]
        if name.startswith(("M2", "M3")):
            delays = [(specs[v]["taps"]-1)/(2*f["sample_rate_hz"]) for v, f in zip(active[name], extracted)]
            delay_range = [min(delays), max(delays)]
        metrics_rows.append({"method": name, "variants_used": ";".join(variants_used), **m,
                             "coin_fpr_delta_pp": 100*(m["coin_fpr"]-base["coin_fpr"]),
                             "coin_fpr_relative_reduction": reduction, "recall_delta_pp": recall_change,
                             "battery_f1_delta": m["f1"]-base["f1"],
                             "meets_recall_constraint": recall_change >= -cfg["recall_tolerance_vs_m0_pp"]-1e-10,
                             "meets_joint_success_criteria": reduction is not None
                             and reduction >= cfg["success_criteria"]["coin_fpr_relative_reduction"]
                             and recall_change >= -cfg["success_criteria"]["max_recall_drop_pp"]-1e-10
                             and m["f1"] > base["f1"],
                             "max_taps_used": max_taps, "group_delay_min_s": delay_range[0],
                             "group_delay_max_s": delay_range[1]})
        for target in sorted(set([base["recall"], cfg["inner_target_battery_recall"]])):
            matched_rows.append({"method": name, "target_battery_recall": target,
                                 **operating_point(labels, scores, target)})
        for i, key in enumerate(ids):
            predictions.append({"method": name, "variant": active[name][i], **fold_data[i],
                                "score": scores[i], "threshold": thresholds[name][i],
                                "predict_battery": int(pred[i]), "weak_battery": int(weak[i]),
                                "specimen_type_seen_in_outer_train": int(subtype_seen[i])})
        for region, mask, target in ([ (kind, specimen == kind, kind.startswith("CR")) for kind in sorted(set(specimen)) ]
                + [("Weak Battery", weak, True),
                   ("Other Battery", (labels == "Battery") & ~weak, True),
                   ("Battery type seen in training", (labels == "Battery") & subtype_seen, True),
                   ("Battery type absent in training", (labels == "Battery") & ~subtype_seen, True)]):
            problems = int(np.count_nonzero(mask & (pred != target)))
            count = int(mask.sum())
            subgroup.append({"method": name, "subgroup": region, "n": count, "errors": problems,
                             "metric": "recall" if target else "false_positive_rate",
                             "value": (1-problems/count if target else problems/count) if count else None})
    modeling_seconds = perf_counter()-start
    by_name = {r["method"]: r for r in metrics_rows}
    candidates = [by_name[name] for name in PRIMARY if by_name[name]["meets_recall_constraint"]]
    priority = lambda r: (r["coin_fpr"], r["empty_fpr"], -r["f1"],
                          max(len(specs[v]["inputs"]) for v in actions[r["method"]]), r["method"])
    shortlist = sorted(candidates, key=priority)

    # Refit configurations on all development data for review; their thresholds
    # come from a new grouped OOF sweep, not the final refit's training scores.
    full_fits = {}
    for variant, mat in matrices.items():
        full_fits[variant], choices = tune(mat, labels, outer, cfg["regularization_c"],
                                           cfg["inner_target_battery_recall"], specs[variant].get("taps", 0))
        for t in choices:
            tuning.append({"scope": "all_development_3fold_oof", "variant": variant, "c": t["c"],
                           "inner_average_precision": t["inner_ap"], **t["inner"]})
    refits, final_thresholds = {}, []
    for name, variants in actions.items():
        variant = min(variants, key=lambda k: full_fits[k]["decision_key"])
        f = full_fits[variant]
        model = fit_logistic(matrices[variant], y, f["c"])
        refits[name] = {"variant": variant, "c": f["c"], "threshold": f["inner"]["threshold"],
                        "training_oof_operating_point": f["inner"], "inputs": specs[variant]["inputs"],
                        "fit_all_development": model}
        final_thresholds.append({"method": name, "variant": variant, "c": f["c"], **f["inner"]})

    save_csv("oof_predictions.csv", predictions)
    save_csv("metrics.csv", metrics_rows)
    save_csv("outer_fold_metrics.csv", fold_metrics)
    save_csv("subgroup_metrics.csv", subgroup)
    save_csv("matched_recall_diagnostic.csv", matched_rows)
    save_csv("regularization_search.csv", tuning)
    save_csv("selected_thresholds.csv", final_thresholds)
    save_json("model_configurations.json", {**fingerprints, "experiment": cfg, "specs": specs,
              "families": families, "outer_training_fits": selected_by_fold, "development_candidate_fits": refits,
              "recommended_for_review": shortlist[0]["method"], "recall_eligible_primary_methods_ranked": [r["method"] for r in shortlist],
              "status": "Development model-selection estimates; awaiting approval before any held-out evaluation.",
              "runtime_seconds": {"matched_feature_extraction_608_trials": feature_seconds,
                                  "nested_training_selection_and_oof_metrics": modeling_seconds}})
    from diagnostics.phase4a.figures import make_figures
    failures = make_figures(OUT, by_name, curves, predictions, dev, shortlist, refits)
    save_csv("representative_error_cases.csv", failures)
    print("Recommended for review:", shortlist[0]["method"], "| nested OOF rows:", len(predictions))


if __name__ == "__main__":
    main()
