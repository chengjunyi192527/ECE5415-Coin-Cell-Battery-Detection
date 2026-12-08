"""Materialize local LaTeX figures and tables from archived study outputs."""

import argparse
from collections import Counter
import csv
from pathlib import Path
from shutil import copy2

from PIL import Image


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def pct(value):
    return f"{100 * float(value):.1f}" + r"\%"


def write(table_dir, name, lines):
    (table_dir / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(root, output):
    figures, tables = (output / name for name in ("figures", "tables"))
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    evidence = root / "deliverables/presentation/evidence"
    bank = root / "deliverables/presentation/draft/slide7_assets"
    assets = {
        "detector_coin": (evidence / "screen_coin_penny.png", None),
        "detector_battery": (evidence / "screen_battery_cr1632.png", None),
        "detector_coin_cool": (evidence / "screen_coin_cool_trace_nickel.png", None),
        "extended_roi": (evidence / "roi_configurations.png", (341, 90, 661, 279)),
        "hsv_mask": (evidence / "color_segmentation.png", (672, 90, 991, 279)),
        "development_psd": (root / "results/frequency_analysis/03_class_aggregate.png", (22, 91, 707, 391)),
        "ma_trial": (root / "results/filter_design/02_development_raw_vs_filtered.png", (24, 90, 1385, 348)),
        "bank_order20": (bank / "magnitude_order_20.png", None),
        "bank_cr2032": (bank / "development_trial_aligned_channels.png", None),
    }
    for name, (source, crop) in assets.items():
        out = figures / f"{name}.png"
        if crop is None:
            copy2(source, out)
        else:
            with Image.open(source) as img:
                assert crop[2] <= img.width and crop[3] <= img.height
                img.crop(crop).save(out)

    end = r" \\"
    split = Counter((r["ground_truth"], r["split"]) for r in rows(root / "Data/processed/dataset_split.csv"))
    dataset = [r"\begin{table}[!b]", r"\centering",
               r"\caption{Trial counts by physical class and frozen split.}",
               r"\label{tab:data}", r"\begin{tabular}{lrrr}", r"\toprule",
               "Class & Development & Held out & All" + end, r"\midrule"]
    for name in ("Battery", "Coin", "Empty", "Total"):
        counts = [sum(v for (cls, s), v in split.items() if s == p and (name == cls or name == "Total"))
                  for p in ("development", "test")]
        dataset.append(f"{name} & {counts[0]} & {counts[1]} & {sum(counts)}" + end)
    write(tables, "dataset", dataset + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    summary = rows(root / "results/frequency_analysis/frequency_band_summary.csv")
    low = {r["group"]: pct(r["relative_0_1_median"]) for r in summary
           if r["group_level"] == "class" and r["feature"] == "battery_cool_chroma"}
    write(tables, "low_band_shares", [r"\small " + r"\quad ".join(f"{k} {low[k]}" for k in ("Battery", "Coin", "Empty"))])

    ma = {(r["class"], int(r["taps"])): r for r in rows(root / "results/filter_design/moving_average_summary.csv")
          if r["feature"] == "battery_cool_chroma"}
    moving = [r"\begin{table}[t]", r"\centering", r"\caption{Median moving-average effects on development scans.}",
              r"\label{tab:ma}", r"\begin{tabular}{lrr}", r"\toprule",
              "Order & Coin step reduction & Battery peak kept" + end, r"\midrule"]
    for order in (4, 8):
        length = order + 1
        step = 1 - float(ma["Coin", length]["p95_abs_step_retained_median"])
        peak = ma["Battery", length]["peak_retained_median"]
        moving.append(f"{order} & {pct(step)} & {pct(peak)}" + end)
    write(tables, "moving_average", moving + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])

    scores = rows(root / "results/classification/final_test/final_metrics.csv")
    assert [r["method"] for r in scores] == ["M0", "M2-5", "M3-21", "N0", "N1", "N2"]
    held = [r"\begin{table}[t]", r"\centering", r"\caption{Frozen held-out operating points on 196 repeat scans.}",
            r"\label{tab:test}", r"\begin{tabular}{lrrrr}", r"\toprule",
            "Model & Coin FPR & Empty FPR & Battery recall & F1" + end, r"\midrule"]
    for r in scores:
        fields = [r["method"], *[pct(r[k]) for k in ("coin_fpr", "empty_fpr", "recall")], f"{float(r['f1']):.4f}"]
        if r["method"] == "N1":
            fields = [r"\textbf{" + entry + "}" for entry in fields]
        held.append(" & ".join(fields) + end)
    write(tables, "held_out", held + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Project tree with authorized evidence and archived summaries")
    parser.add_argument("output", type=Path, help="Output folder for LaTeX figures and tables")
    args = parser.parse_args()
    build(args.source, args.output)
