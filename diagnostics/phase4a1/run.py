"""Reproduce the limited Coin ROI ablation on Phase 4A development folds."""

import csv
import json
from pathlib import Path

import numpy as np

from diagnostics.phase3a.run import FEATURES, TYPES, digest, load_development, rows
from diagnostics.phase4a.features import trial_features
from diagnostics.phase4a.run import HERE as PHASE4A, OUT as HISTORY, folds_for, serial
from diagnostics.phase4a.validation import fit_logistic, metrics, operating_point, score, self_check, tune

OUT = HISTORY.parent / "phase4a1"
CONTROLS = ("M0", "M1", "M2-5", "M3-21", "M4")
EPSILON = 1e-12
DISTRIBUTIONS = ("coin_warm_mean", "coin_warm_peak", "raw_battery_mean",
                 "raw_battery_peak", "battery_relative_activity")


def write_csv(name, records):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def extract(dev, meta, ids, cfg):
    delay = (max(cfg["bank_lengths"])-1)//2
    coin_column = 1 + FEATURES.index("coin_warm_chroma")
    trial_data = []
    for key in ids:
        samples = dev[key]
        features = trial_features(samples, meta[key], cfg)
        coin = samples[delay:-delay, coin_column]
        coin_mean = coin.mean()
        battery_mean = features["raw_battery_mean"]
        relative = battery_mean/(battery_mean+coin_mean+EPSILON)
        trial_data.append({**features, "coin_warm_mean": coin_mean, "coin_warm_peak": coin.max(),
                           "battery_relative_activity": relative,
                           "bank21_mid_share_squared": features["bank21_mid_share"]**2})
    assert all(np.isfinite(list(row.values())).all() for row in trial_data)
    assert all(0 <= row["battery_relative_activity"] <= 1 for row in trial_data)
    return trial_data


def ablations(spatial):
    n0 = (*spatial, "coin_warm_mean", "coin_warm_peak")
    n1 = (*n0, "battery_relative_activity")
    n2 = (*n1, "bank21_mid_share")
    return {"N0": n0, "N1": n1, "N2": n2, "N3": (*n1, "fft_mid_share"),
            "N2-Q": (*n2, "bank21_mid_share_squared")}


def main():
    self_check()
    cfg = json.loads((PHASE4A / "config.json").read_text(encoding="utf-8"))
    old_config = json.loads((HISTORY / "model_configurations.json").read_text(encoding="utf-8"))
    historical_fits = old_config["development_candidate_fits"]
    assert old_config["experiment"] == cfg
    assert all(not name.startswith("coin_warm") for spec in old_config["specs"].values()
               for name in spec["inputs"])
    specs = ablations(tuple(old_config["specs"]["M1"]["inputs"]))
    meta, dev, _, fingerprints = load_development()
    assert all(old_config[k] == v for k, v in fingerprints.items())
    folds_path = HISTORY / "validation_folds.csv"
    fold_rows = list(rows(folds_path))
    ids = [r["video_id"] for r in fold_rows]
    assert len(set(ids)) == len(ids) and set(ids) == set(dev)
    labels = np.array([meta[k]["ground_truth"] for k in ids])
    groups = np.array([meta[k][cfg["group_column"]] for k in ids])
    kinds = np.array([meta[k]["specimen_type"] for k in ids])
    outer, inner = folds_for(labels, groups, cfg)
    for i, row in enumerate(fold_rows):
        assert (row["class"], row["specimen_type"], row[cfg["group_column"]]) == (labels[i], kinds[i], groups[i])
        assert int(row["outer_fold"]) == outer[i]
    for fold, assignments in inner.items():
        field = f"inner_fold_for_outer_{fold}"
        assert [r[field] for i, r in enumerate(fold_rows) if outer[i] == fold] == [""]*sum(outer == fold)
        assert [int(r[field]) for i, r in enumerate(fold_rows) if outer[i] != fold] == assignments.tolist()

    OUT.mkdir(parents=True, exist_ok=True)
    trial_data = extract(dev, meta, ids, cfg)
    assert {r["matched_frames"] for r in trial_data} <= set(range(131, 136))
    previous_features = {r["video_id"]: r for r in rows(HISTORY / "development_trial_features.csv")}
    assert set(previous_features) == set(ids)
    for key, features in zip(ids, trial_data):
        for name in features.keys() & previous_features[key].keys():
            assert np.isclose(features[name], float(previous_features[key][name]), rtol=1e-12, atol=1e-14)
    columns = {name: np.array([row[name] for row in trial_data]) for name in trial_data[0]}
    distributions = []
    for kind in TYPES:
        mask = kinds == kind
        for name in DISTRIBUTIONS:
            distribution = columns[name][mask]
            q = np.quantile(distribution, [0, .25, .5, .75, 1])
            distributions.append({"specimen_type": kind, "feature": name, "n": len(distribution),
                                  **dict(zip(("min", "q25", "median", "q75", "max"), q))})
    write_csv("feature_distributions.csv", distributions)
    write_csv("development_trial_features.csv", [{**row, **feat} for row, feat in zip(fold_rows, trial_data)])

    previous = {method: {} for method in CONTROLS}
    historical_oof = HISTORY / "oof_predictions.csv"
    for row in rows(historical_oof):
        method, key = row["method"], row["video_id"]
        if method in previous:
            assert key not in previous[method]
            previous[method][key] = row
    for records in previous.values():
        assert set(records) == set(ids)
        assert all(all(records[r["video_id"]][field] == value for field, value in r.items()) for r in fold_rows)
    scores = {name: np.array([float(records[k]["score"]) for k in ids]) for name, records in previous.items()}
    thresholds = {name: np.array([float(records[k]["threshold"]) for k in ids]) for name, records in previous.items()}
    for name, records in previous.items():
        assert np.array_equal(scores[name] >= thresholds[name], [int(records[k]["predict_battery"]) for k in ids])

    target = cfg["inner_target_battery_recall"]
    truth = (labels == "Battery").astype(float)
    fold_fits = []
    refits = {name: historical_fits[name] for name in CONTROLS}
    tuning = []
    for name, inputs in specs.items():
        x = np.column_stack([columns[key] for key in inputs])
        scores[name] = np.full(len(x), np.nan)
        thresholds[name] = np.full(len(x), np.nan)
        taps = 21 if name in ("N2", "N2-Q") else 0
        for fold in (*inner, None):
            train = outer != fold if fold is not None else np.ones(len(x), dtype=bool)
            assignments = inner[fold] if fold is not None else outer
            chosen, choices = tune(x[train], labels[train], assignments, cfg["regularization_c"], target, taps)
            point = chosen["inner"]
            model = fit_logistic(x[train], truth[train], chosen["c"])
            setting = {"variant": name, "inputs": inputs, "c": chosen["c"], "threshold": point["threshold"]}
            scope = f"outer_{fold}_inner_oof" if fold is not None else "all_development_3fold_oof"
            tuning.extend({"method": name, "scope": scope, "c": option["c"],
                           "inner_average_precision": option["inner_ap"], **option["inner"]} for option in choices)
            if fold is None:
                refits[name] = {**setting, "training_oof_operating_point": point, "fit_all_development": model}
            else:
                scores[name][~train] = score(model, x[~train])
                thresholds[name][~train] = point["threshold"]
                fold_fits.append({"outer_fold": fold, **setting, "inner_oof_operating_point": point,
                                  "fit_train_only": model})
        assert np.isfinite(scores[name]).all() and np.isfinite(thresholds[name]).all()

    prediction = {name: values >= thresholds[name] for name, values in scores.items()}
    total = {name: metrics(labels, prediction[name], values) for name, values in scores.items()}
    historical_metrics = {r["method"]: r for r in rows(HISTORY / "metrics.csv")}
    for name in CONTROLS:
        assert all(np.isclose(v, float(historical_metrics[name][k]), rtol=0, atol=1e-12)
                   for k, v in total[name].items())
    base = total["M0"]
    main_table, by_fold, by_type, matched, predictions = [], [], [], [], []
    for name, values in scores.items():
        r = total[name]
        relative_drop = 1-r["coin_fpr"]/base["coin_fpr"] if base["coin_fpr"] else None
        recall_delta = 100*(r["recall"]-base["recall"])
        within_recall = recall_delta >= -cfg["recall_tolerance_vs_m0_pp"]-1e-10
        main_table.append({"method": name, "source": "Phase 4A" if name in CONTROLS else "Phase 4A.1", **r,
                           "coin_fpr_delta_pp_vs_m0": 100*(r["coin_fpr"]-base["coin_fpr"]),
                           "coin_fpr_relative_reduction_vs_m0": relative_drop,
                           "recall_delta_pp_vs_m0": recall_delta, "within_m0_recall_constraint": within_recall,
                           "f1_delta_vs_m0": r["f1"]-base["f1"], "meets_original_joint_goal":
                               within_recall and relative_drop is not None
                               and relative_drop >= cfg["success_criteria"]["coin_fpr_relative_reduction"]
                               and r["f1"] > base["f1"]})
        for fold in inner:
            mask = outer == fold
            by_fold.append({"method": name, "outer_fold": fold, "threshold": thresholds[name][mask][0],
                            **metrics(labels[mask], prediction[name][mask], values[mask])})
        for kind in TYPES:
            mask = kinds == kind
            is_battery = labels[mask][0] == "Battery"
            errors = np.count_nonzero(prediction[name][mask] != is_battery)
            by_type.append({"method": name, "specimen_type": kind, "n": int(mask.sum()),
                            "error_type": "FN" if is_battery else "FP",
                            "errors": int(errors), "error_rate": errors/mask.sum()})
        for recall in (base["recall"], target):
            point = operating_point(labels, values, recall)
            matched.append({"method": name, "target_recall": recall,
                            "coin_fp": round(point["coin_fpr"]*r["n_coin"]),
                            "empty_fp": round(point["empty_fpr"]*r["n_empty"]), **point})
        predictions.extend({"method": name, **row, "score": values[i], "threshold": thresholds[name][i],
                            "predict_battery": int(prediction[name][i])} for i, row in enumerate(fold_rows))

    quarter_rows, quarter_groups = [], []
    for i in np.flatnonzero(kinds == "Quarter"):
        quarter_rows.append({**fold_rows[i], **{key: columns[key][i] for key in DISTRIBUTIONS},
                             "bank21_mid_share": columns["bank21_mid_share"][i],
                             "fft_mid_share": columns["fft_mid_share"][i],
                             **{f"{name}_fp": int(p[i]) for name, p in prediction.items()}})
    for group in sorted(set(groups[kinds == "Quarter"])):
        mask = (kinds == "Quarter") & (groups == group)
        quarter_groups.append({"inferred_recording_group": group, "outer_fold": int(outer[mask][0]),
                               "n_quarter": int(mask.sum()),
                               **{f"{name}_fp": int(p[mask].sum()) for name, p in prediction.items()}})
    paired = []
    for left, right in (("M0", "N0"), ("M1", "N0"), ("N0", "N1"), ("N1", "N2"),
                        ("N1", "N3"), ("N2", "N3"), ("N2", "N2-Q")):
        for kind in ("Coin", "Empty", "Battery", "Quarter"):
            mask = kinds == kind if kind == "Quarter" else labels == kind
            a, b = (prediction[name][mask] != (kind == "Battery") for name in (left, right))
            paired.append({"reference": left, "comparison": right, "group": kind, "n": int(mask.sum()),
                           "errors_removed": int(np.count_nonzero(a & ~b)),
                           "errors_added": int(np.count_nonzero(~a & b)),
                           "persistent_errors": int(np.count_nonzero(a & b))})
    for name, records in (("classification_comparison.csv", main_table), ("outer_fold_metrics.csv", by_fold),
                          ("specimen_errors.csv", by_type), ("matched_recall.csv", matched),
                          ("oof_predictions.csv", predictions), ("quarter_trials.csv", quarter_rows),
                          ("quarter_errors_by_group.csv", quarter_groups), ("paired_ablation_errors.csv", paired),
                          ("regularization_search.csv", tuning)):
        write_csv(name, records)

    eligible = [r for r in main_table if r["method"] in specs and r["within_m0_recall_constraint"]
                and r["coin_fpr"] < base["coin_fpr"] and r["f1"] > base["f1"]]
    ranked = sorted(eligible, key=lambda r: (r["coin_fpr"], r["empty_fpr"], -r["f1"],
                                             len(specs[r["method"]])))
    winner = ranked[0]["method"] if ranked else None
    candidate_sets = ["M0", "M2-5", "M3-21"] if winner is None else ["M0", "N0", winner]
    candidates = list(dict.fromkeys(candidate_sets))
    config = {**fingerprints, "phase4a_folds_sha256": digest(folds_path),
              "phase4a_oof_sha256": digest(historical_oof), "experiment": cfg,
              "ratio_epsilon": EPSILON, "outer_training_fits": fold_fits,
              "development_candidate_fits": refits,
              "selection_rule": "Require lower Coin FPR and higher F1 than M0 at the nested operating points "
              "and no more than two absolute points of recall loss. Among eligible new methods rank by "
              "lower Coin FPR, then lower Empty FPR, higher F1 and fewer inputs.",
              "eligible_new_methods_ranked": [row["method"] for row in ranked],
              "proposed_held_out_candidates": candidates,
              "status": "Proposals for student review. Held-out evaluation requires student approval."}
    (OUT/"model_configurations.json").write_text(json.dumps(config, default=serial, indent=2, allow_nan=False)+"\n",
                                                 encoding="utf-8")
    from diagnostics.phase4a1.figures import make_figures
    make_figures(OUT, columns, kinds, DISTRIBUTIONS, total, matched, quarter_groups, paired)
    print(f"{len(fold_rows)} development trials, {len(predictions)} pooled outer OOF records")
    print("Proposed held-out candidates:", ", ".join(candidates))


if __name__ == "__main__":
    main()
