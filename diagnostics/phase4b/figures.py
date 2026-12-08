"""English presentation figures from the final evaluation record."""

import math

import numpy as np

from diagnostics.phase2a.run import font
from diagnostics.phase3a.figures import INK, PALETTE, axes, legend, page

SUBGROUP_METRICS = ("coin_fpr", "empty_fpr", "recall")
SUBGROUP_LABELS = ("Coin FPR", "Empty FPR", "Battery recall")


def save(image, out, name):
    image.save(out/name, dpi=(300, 300))


def performance_table(out, names, results):
    image, d = page("Final classification performance | Held-out test",
                    "196 repeat scans: 97 Battery, 72 Coin and 27 Empty. "
                    "Thresholds were calibrated on development data.", height=515)
    fields = (*SUBGROUP_METRICS, "precision", "f1", "accuracy", "roc_auc", "average_precision")
    headers = ("Coin FPR", "Empty FPR", "Recall", "Precision", "F1", "Accuracy", "ROC-AUC", "AP")
    positions = np.linspace(273, 1370, len(fields))
    for x, label in zip(positions, headers):
        d.text((x, 114), label, fill=INK, anchor="mm", font=font(19))
    for i, method in enumerate(names):
        y = 142+51*i
        selected = method == "N1"
        d.rounded_rectangle((25, y, 1421, y+45), radius=6,
                            fill="#dceee9" if selected else ("white" if i % 2 == 0 else "#edf3f9"))
        d.text((43, y+23), method + (" (primary)" if selected else ""),
               fill=INK, anchor="lm", font=font(21))
        for x, f in zip(positions, fields):
            value = results[method][f]
            if f in (*SUBGROUP_METRICS, "precision", "accuracy"):
                shown = f"{100*value:.1f}%"
            else:
                shown = f"{value:.4f}" if f == "f1" else f"{value:.3f}"
            d.text((x, y+23), shown, fill=INK, anchor="mm", font=font(21))
    d.text((30, 475), "Battery is the positive class. AP is average precision.", fill=INK, font=font(17))
    save(image, out, "01_final_performance_table.png")


def rates(out, names, results):
    image, d = page("False alarms and Battery recall | Held-out test",
                    "One fixed development-calibrated threshold per model. N1 was designated primary before scoring.",
                    height=555)
    x, y, w, h = 82, 126, 1288, 280
    p = axes(d, (x, y, w, h), [], range(0, 101, 25), -.52, len(names)-.48, 0, 100,
             "Coin and Empty are separate negative groups", "Percent", "")
    for i, method in enumerate(names):
        for j, key in enumerate(SUBGROUP_METRICS):
            center = i+.23*(j-1)
            value = 100*results[method][key]
            a, b = p([center-.10, center+.10], [value, 0])
            d.rectangle((*a, *b), fill=PALETTE[j])
            d.text(((a[0]+b[0])/2, a[1]-4), f"{value:.1f}", anchor="mb", fill=INK, font=font(15))
        d.text((p([i], [0])[0][0], y+h+15), method, anchor="mt", fill=INK, font=font(22))
    legend(d, zip(PALETTE, SUBGROUP_LABELS), 502, x0=80, spacing=230)
    save(image, out, "02_fpr_and_recall.png")


def confusion_panels(out, names, confusions):
    image, d = page("Confusion matrices | Held-out test",
                    "Each cell is a trial count. Coin and Empty are both classified as negative.", height=665)
    for i, name in enumerate(names):
        x, y = 30+473*(i % 3), 101+263*(i//3)
        d.rounded_rectangle((x, y, x+443, y+234), radius=10, fill="white",
                            outline="#147e6d" if name == "N1" else "#dde6ed", width=2)
        d.text((x+14, y+11), name, fill=INK, font=font(23))
        for k, header in enumerate(("Pred. negative", "Pred. Battery")):
            d.text((x+192+148*k, y+62), header, fill=INK, anchor="mm", font=font(15))
        for k, row in enumerate(r for r in confusions if r["method"] == name):
            dy = y+80+48*k
            positive = row["physical_class"] == "Battery"
            d.text((x+16, dy+20), row["physical_class"], fill=INK, anchor="lm", font=font(16))
            for j, field in enumerate(("predicted_negative", "predicted_battery")):
                count = row[field]
                px = x+192+148*j
                color = "#b65739" if bool(j) != positive else "#147e6d"
                d.rounded_rectangle((px-64, dy, px+64, dy+41), radius=5,
                                    fill=(*bytes.fromhex(color[1:]), int(22+135*count/row["n"])))
                d.text((px, dy+20), str(count), fill=INK, anchor="mm", font=font(22))
    save(image, out, "03_confusion_matrices.png")


def development_compare(out, names, results, previous):
    image, d = page("Development versus held-out | Classification",
                    "Development uses nested outer OOF operating points. Held-out uses a single frozen cutoff per model.",
                    height=775)
    for i, (key, caption) in enumerate(zip((*SUBGROUP_METRICS, "f1"), (*SUBGROUP_LABELS, "Battery F1"))):
        x, y = 79+701*(i % 2), 122+289*(i//2)
        p = axes(d, (x, y, 596, 192), [], range(0, 101, 25), -.48, len(names)-.52, 0, 100,
                 caption, "Percent", "")
        for j, method in enumerate(names):
            for k, value in enumerate((float(previous[method][key]), results[method][key])):
                offset = j+.23*(k-.5)
                a, b = p([offset-.105, offset+.105], [100*value, 0])
                d.rectangle((*a, *b), fill=("#738da7", "#147e6d")[k])
            d.text((p([j], [0])[0][0], y+206), method, anchor="mt", fill=INK, font=font(15))
    legend(d, (("#738da7", "Development OOF"), ("#147e6d", "Held-out test")), 722, x0=80, spacing=230)
    save(image, out, "04_development_vs_held_out.png")


def score_curves(out, names, results, curves, *, precision_recall):
    if precision_recall:
        title, xl, yl = "Precision–recall curves", "Battery recall", "Battery precision"
        xf, yf, legend_metric, label = "recall", "precision", "average_precision", "AP"
        filename = "06_precision_recall_curves.png"
    else:
        title, xl, yl = "ROC curves", "Overall false-positive rate", "Battery recall"
        xf, yf, legend_metric, label = "fpr", "recall", "roc_auc", "AUC"
        filename = "05_roc_curves.png"
    image, d = page(f"{title} | Held-out test",
                    "Post-hoc descriptive score sweeps. Circles mark the frozen development-calibrated operating points.",
                    width=1450, height=635)
    t = np.linspace(0, 1, 6)
    p = axes(d, (85, 113, 1005, 444), t, t, 0, 1, 0, 1, "Battery versus Coin and Empty", yl, xl)
    if precision_recall:
        base = results["M0"]
        prevalence = base["n_battery"]/(base["n_battery"]+base["n_coin"]+base["n_empty"])
        d.line(p([0, 1], [prevalence, prevalence]), fill="#95a2ad", width=2)
    else:
        d.line(p([0, 1], [0, 1]), fill="#95a2ad", width=2)
    for i, (name, color) in enumerate(zip(names, PALETTE)):
        c, r = curves[name], results[name]
        xs, ys = c[xf], c[yf]
        if precision_recall:
            # Right-endpoint precision at each recall increment matches the AP calculation.
            xs, ys = np.repeat(xs, 2)[:-1], np.repeat(ys, 2)[1:]
        d.line(p(xs, ys), fill=color, width=4 if name == "N1" else 2)
        xval = r["recall"] if precision_recall else r["fp"]/(r["fp"]+r["tn"])
        yval = r["precision"] if precision_recall else r["recall"]
        x, y = p([xval], [yval])[0]
        d.ellipse((x-5, y-5, x+5, y+5), outline=color, fill="white", width=2)
        ly = 168+58*i
        d.line((1135, ly+8, 1167, ly+8), fill=color, width=4)
        d.text((1179, ly), f"{name} ({label} {r[legend_metric]:.3f})", fill=INK, font=font(19))
    save(image, out, filename)


def ablation_plot(out, ablation):
    image, d = page("Spatial and temporal comparisons | Held-out test",
                    "Changes are candidate minus reference at each model's frozen threshold. "
                    "The M2-5 to M3-21 comparison changes multiple inputs.", height=545)
    fields = ("coin_fpr", "empty_fpr", "recall", "f1")
    labels = ("Coin FPR Δ", "Empty FPR Δ", "Battery recall Δ", "F1 Δ")
    xx = (658, 840, 1043, 1246)
    for x, name in zip(xx, labels):
        d.text((x, 116), name, fill=INK, anchor="mm", font=font(18))
    for i, row in enumerate(ablation):
        y = 146+68*i
        d.rounded_rectangle((25, y, 1420, y+61), radius=6, fill="white")
        d.text((45, y+8), f"{row['reference']} to {row['candidate']}", fill=INK, font=font(19))
        d.text((45, y+35), row["contrast"], fill=INK, font=font(16))
        for j, (x, field) in enumerate(zip(xx, fields)):
            value = row[f"{field}_delta_pp"]
            good = value < 0 if j < 2 else value > 0
            color = "#137f6e" if good else ("#b34f32" if value else INK)
            d.text((x, y+30), f"{value:+.1f}" if abs(value) >= .05 else f"{value:+.2f}",
                   fill=color, anchor="mm", font=font(23))
    d.text((30, 506), "All changes are percentage points. Lower FPR and higher recall or F1 are favorable.",
           fill=INK, font=font(16))
    save(image, out, "07_spatial_temporal_ablation.png")


def failure_traces(out, cases):
    image, d = page("Representative N1 failure cases | Held-out test",
                    "Actual clip traces. Cases use the median-margin rule within each available error subgroup.",
                    height=1030)
    plotted = [np.asarray(row["time_chroma"]) for row in cases if row["available_errors"]]
    ymax = max(5, 5*math.ceil(max((100*v[:, 1:].max() for v in plotted), default=0)/5))
    for i, row in enumerate(cases):
        y = 137+282*i
        if not row["available_errors"]:
            d.text((76, y), f"{row['group']} | No errors of this type", fill=INK, font=font(20))
            continue
        signal = np.asarray(row["time_chroma"])
        failure = "false negative" if row["class"] == "Battery" else "false positive"
        title = (f"{row['specimen_type']} {failure} | score {row['score']:.3f} "
                 f"vs. cutoff {row['threshold']:.3f} | {row['video_id'].rsplit('/', 1)[-1]}")
        p = axes(d, (76, y, 1280, 192), range(0, 11, 2), np.linspace(0, ymax, 5), 0, 10, 0, ymax,
                 title, "Chroma (% of full scale)", "Seconds from clip start")
        left = signal[15, 0]
        right = signal[-16, 0]
        a, b = p([left, right], [ymax, 0])
        d.rectangle((*a, *b), fill=(157, 184, 210, 45))
        for j, color in enumerate(("#b85938", "#1764ac", "#147e6d")):
            d.line(p(signal[:, 0], 100*signal[:, j+1]), fill=color, width=2)
    legend(d, (("#b85938", "Coin warm"), ("#1764ac", "Battery cool"),
               ("#147e6d", "Gap cool"), ("#9eb8d2", "Matched centers")), 986, spacing=205)
    save(image, out, "08_representative_failures.png")


def make_figures(out, names, results, previous, curves, confusions, ablation, cases):
    performance_table(out, names, results)
    rates(out, names, results)
    confusion_panels(out, names, confusions)
    development_compare(out, names, results, previous)
    score_curves(out, names, results, curves, precision_recall=False)
    score_curves(out, names, results, curves, precision_recall=True)
    ablation_plot(out, ablation)
    failure_traces(out, cases)
