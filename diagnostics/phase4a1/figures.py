"""English figures from the saved development-only classification experiment."""

import math

import numpy as np

from diagnostics.phase2a.run import font
from diagnostics.phase3a.figures import INK, PALETTE, axes, legend, page
from diagnostics.phase3a.run import TYPES
from diagnostics.phase4a.figures import bars


def upper(values, square=False):
    """Use a readable upper tick and retain every observation in the panel."""
    limit = float(np.max(values))
    step = 2 if square else 1
    return step*math.ceil(limit/step)


def distribution_plot(out, columns, kinds, distribution_keys):
    img, d = page("Trial-level chroma distributions | Development Validation",
                  "Boxes show the interquartile range and median. Dots show every trial. "
                  "Percent axes differ by descriptor.", height=1190)
    titles = ("Coin ROI warm mean", "Coin ROI warm peak", "Battery ROI cool mean",
              "Battery ROI cool peak", "Battery-to-coin relative activity")
    rng = np.random.default_rng(5415)
    for i, (key, title) in enumerate(zip(distribution_keys, titles)):
        x, y = 76+(i % 2)*704, 115+(i//2)*353
        data = 100*columns[key]
        ymax = 100 if key == "battery_relative_activity" else upper(data)
        unit = "Relative activity (%)" if key == "battery_relative_activity" else "Chroma (% of full scale)"
        plot = axes(d, (x, y, 600, 228), [], np.linspace(0, ymax, 5),
                    -.5, 6.5, 0, ymax, title, unit, "")
        for j, (kind, color) in enumerate(zip(TYPES, PALETTE)):
            values = data[kinds == kind]
            for px, py in plot(j+rng.uniform(-.24, .24, len(values)), values):
                d.ellipse((px-2, py-2, px+2, py+2), fill=(*bytes.fromhex(color[1:]), 100))
            lo, median, hi = np.quantile(values, [.25, .5, .75])
            p, q = plot([j-.28, j+.28], [hi, lo])
            d.rectangle((*p, *q), outline=color, width=2)
            d.line(plot([j-.28, j+.28], [median, median]), fill=color, width=3)
            at = plot([j], [0])[0][0]
            d.text((at, y+239), kind, fill=INK, anchor="mt", font=font(15))
            d.text((at, y+259), f"n={len(values)}", fill=INK, anchor="mt", font=font(13))
    img.save(out/"01_feature_distributions.png")


def spatial_scatter(out, columns, kinds):
    img, d = page("Coin ROI mean versus Battery ROI mean | Development Validation",
                  "One point per full trial, summarized on the common valid interval. "
                  "Outlines mark Quarter scans.", height=625)
    warm, cool = (100*columns[name] for name in ("coin_warm_mean", "raw_battery_mean"))
    xmax, ymax = upper(warm, square=True), upper(cool, square=True)
    plot = axes(d, (78, 120, 1255, 380), np.linspace(0, xmax, 5), np.linspace(0, ymax, 6),
                0, xmax, 0, ymax, "All 608 development trials",
                "Battery ROI cool mean (% of full scale)", "Coin ROI warm mean (% of full scale)")
    for kind, color in zip(TYPES, PALETTE):
        mask = kinds == kind
        for x, y in plot(warm[mask], cool[mask]):
            if kind == "Quarter":
                d.ellipse((x-4, y-4, x+4, y+4), outline=color, width=2)
            else:
                d.ellipse((x-3, y-3, x+3, y+3), fill=(*bytes.fromhex(color[1:]), 145))
    legend(d, zip(PALETTE, TYPES), 571, spacing=184)
    img.save(out/"02_coin_battery_scatter.png")


def matched_plot(out, matched):
    img, d = page("False positives at matched Battery recall | Development Validation",
                  "Thresholds sweep pooled outer OOF scores for descriptive comparison. "
                  "These points are separate from the inner-trained thresholds.", height=680)
    targets = sorted({r["target_recall"] for r in matched})
    for j, target in enumerate(targets):
        block = [r for r in matched if r["target_recall"] == target]
        x, y = 79, 114+258*j
        plot = axes(d, (x, y, 1290, 169), [], [0, 25, 50, 75, 100],
                    -.55, len(block)-.45, 0, 100, f"{100*target:g}% Battery recall", "FPR (%)", "")
        for i, r in enumerate(block):
            for k, key in enumerate(("coin_fpr", "empty_fpr")):
                value = 100*r[key]
                offset = i+.22*(k-.5)
                p, q = plot([offset-.1, offset+.1], [value, 0])
                d.rectangle((*p, *q), fill=PALETTE[k])
                d.text(((p[0]+q[0])/2, p[1]-4), f"{value:.1f}", fill=INK, anchor="mb", font=font(12))
            at = plot([i], [0])[0][0]
            d.text((at, y+178), r["method"], fill=INK, anchor="mt", font=font(15))
    legend(d, zip(PALETTE, ("Coin FPR", "Empty FPR")), 630, spacing=180)
    img.save(out/"04_matched_recall.png")


def quarter_plot(out, total, groups, paired):
    img, d = page("Quarter false positives by recording group | Development Validation",
                  "Counts use each outer fold's training-selected threshold. Groups are inferred "
                  "from the recording metadata.", height=321+48*len(groups))
    xpos = 245
    names = tuple(total)
    column_width = 116
    for i, name in enumerate(names):
        d.text((xpos+column_width*i, 102), name, fill=INK, anchor="mm", font=font(18))
    for j, row in enumerate(groups):
        y = 140+48*j
        kind = f"{row['inferred_recording_group']} | Fold {row['outer_fold']}"
        d.text((26, y+20), kind, fill=INK, anchor="lm", font=font(15))
        for i, name in enumerate(names):
            pos = xpos+column_width*i
            fp, n = row[f"{name}_fp"], row["n_quarter"]
            d.rounded_rectangle((pos-47, y, pos+47, y+40), radius=4,
                                fill=(191, 85, 38, round(22+138*fp/n)))
            d.text((pos, y+20), f"{fp}/{n}", fill=INK, anchor="mm", font=font(17))
    y = 155+48*len(groups)
    d.text((26, y), "Paired changes on the same Quarter trials", fill=INK, font=font(18))
    selected = [r for r in paired if r["group"] == "Quarter" and r["reference"] != "M0"]
    for j, row in enumerate(selected):
        caption = f"{row['reference']} to {row['comparison']}"
        changes = f"{row['errors_removed']} removed, {row['errors_added']} added"
        x, top = 26+465*(j % 3), y+37+57*(j//3)
        d.text((x, top), caption, fill=INK, font=font(16))
        d.text((x, top+22), changes, fill=INK, font=font(15))
    img.save(out/"05_quarter_errors.png")


def make_figures(out, columns, kinds, distribution_keys, total, matched, quarter_groups, paired):
    distribution_plot(out, columns, kinds, distribution_keys)
    spatial_scatter(out, columns, kinds)
    bars(out, total, [("Phase 4A controls and targeted additions", tuple(total))],
         "Classification operating points | Development Validation",
         "Grouped nested OOF predictions. Lower is better for Coin and Empty FPR, "
         "while higher is better for Battery recall.", "03_classification_rates.png")
    matched_plot(out, matched)
    quarter_plot(out, total, quarter_groups, paired)
