"""Check code, archived FIR parameters and aggregate classifier counts."""

import csv
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from diagnostics.phase3a.run import digest, self_check as spectral_check
from diagnostics.phase3b.run import validate_student_bank
from diagnostics.phase3b.student_bank import design
from diagnostics.phase4a.validation import self_check as logistic_check


def verify(root):
    spectral_check()
    logistic_check()
    target = root / "results/classification/final_test"
    lock = target / "frozen_model_configurations.json"
    assert digest(lock) == (target / "freeze.sha256").read_text().split()[0]
    freeze = json.loads(lock.read_text(encoding="utf-8"))
    assert freeze["primary_candidate"] == "N1"
    assert freeze["trial_counts"]["development"] == 608 and freeze["trial_counts"]["test"] == 196
    bank = freeze["filters"]["hamming_bank_21"]
    for clock, saved in bank["coefficients_by_sampling_rate_hz"].items():
        fs = float(Fraction(clock))
        coefficients = design(21, fs, *bank["boundaries_hz"])
        np.testing.assert_allclose(coefficients, saved, rtol=0, atol=1e-14)
        assert validate_student_bank(coefficients, 21, fs)["group_delay_samples_away_from_zeros"] == 10
    with (target / "final_metrics.csv").open(newline="", encoding="utf-8") as stream:
        metrics = list(csv.DictReader(stream))
    assert [row["method"] for row in metrics] == freeze["method_order"]
    for row in metrics:
        model = freeze["models"][row["method"]]
        assert float(row["threshold"]) == model["threshold"]
        for metric, count, total in (("coin_fpr", "coin_fp", "n_coin"),
                                     ("empty_fpr", "empty_fp", "n_empty"),
                                     ("recall", "tp", "n_battery")):
            assert abs(float(row[metric]) - int(row[count]) / int(row[total])) < 1e-12
        tp, fp, fn = (int(row[key]) for key in ("tp", "fp", "fn"))
        assert abs(float(row["f1"]) - (2 * tp) / (2 * tp + fp + fn)) < 1e-12
    print(f"Verified PSD, logistic and FIR checks at {len(bank['coefficients_by_sampling_rate_hz'])} clocks; validated six aggregate rows.")


if __name__ == "__main__":
    verify(Path(__file__).resolve().parents[1])
