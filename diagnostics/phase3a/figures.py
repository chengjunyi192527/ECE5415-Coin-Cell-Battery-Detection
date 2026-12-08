"""English figure panels for the Phase 3A diagnostics."""

import math

import numpy as np
from PIL import Image, ImageDraw

from diagnostics.phase2a.run import font
from diagnostics.phase3a.run import CLASSES, LABELS, OUT, POWER_FLOOR, TYPES

INK = "#23344a"
GRID = "#dce5ee"
PALETTE = ("#1764ac", "#bf5526", "#137f6e", "#9864aa", "#9e6e10", "#ac4b70", "#4a687e")
TINT = ("#c1d8ee", "#f0ceb7", "#b9ded5")


def page(title, note, width=1450, height=820):
    image = Image.new("RGB", (width, height), "#f6f9fc")
    draw = ImageDraw.Draw(image, "RGBA")
    draw.text((25, 12), title, fill=INK, font=font(29))
    draw.text((25, 51), note, fill=INK, font=font(16))
    return image, draw


def axes(draw, box, xticks, yticks, xmin, xmax, ymin, ymax, title, y_label, x_label):
    x, y, w, h = box

    def transform(xs, ys):
        return list(zip(x + w*(np.asarray(xs)-xmin)/(xmax-xmin),
                        y + h*(ymax-np.asarray(ys))/(ymax-ymin)))

    draw.rectangle((x, y, x+w, y+h), fill="white")
    for tick in yticks:
        yy = transform([xmin], [tick])[0][1]
        draw.line((x, yy, x+w, yy), fill=GRID)
        draw.text((x-7, yy), f"{tick:g}", fill=INK, anchor="rm", font=font(13))
    for tick in xticks:
        xx = transform([tick], [ymin])[0][0]
        draw.text((xx, y+h+7), f"{tick:g}", fill=INK, anchor="mt", font=font(13))
    draw.text((x, y-28), title, fill=INK, font=font(17))
    draw.text((x+w, y-8), y_label, fill=INK, anchor="rb", font=font(13))
    draw.text((x+w/2, y+h+27), x_label, fill=INK, anchor="mt", font=font(13))
    return transform


def legend(draw, items, y, x0=65, spacing=195):
    for j, (color, item) in enumerate(items):
        x = x0 + spacing*j
        draw.line((x, y+8, x+22, y+8), fill=color, width=4)
        draw.text((x+29, y), item, fill=INK, font=font(15))


def time_figure(trials, samples):
    image, draw = page("Representative raw and mean-removed signals",
                       "Preselected Phase 2B examples; Battery ROI, Gap and Edge continuous chroma.", height=990)
    selected = [(k, trials[v]) for k, v in samples]
    raw_max = math.ceil(max(d["raw"][:, [4, 6, 8]].max() for _, d in selected)*100/5)*5
    ac_max = math.ceil(max(np.abs(d["ac"][:, [3, 5, 7]]).max() for _, d in selected)*100/5)*5
    for i, (name, trial) in enumerate(selected):
        for j in range(2):
            ymin, ymax = (0, raw_max) if j == 0 else (-ac_max, ac_max)
            x = 75 + j*700
            coord = axes(draw, (x, 129 + i*266, 610, 180), range(0, 11, 2), np.linspace(ymin, ymax, 5),
                         0, 10, ymin, ymax, f"{name} | {'raw' if j == 0 else 'mean removed'}",
                         "Chroma (% of full scale)", "Time from clip start (s)")
            for k, feature in enumerate((3, 5, 7)):
                signal = trial["raw"][:, feature+1] if j == 0 else trial["ac"][:, feature]
                draw.line(coord(trial["raw"][:, 0], 100*signal), fill=PALETTE[k], width=2)
    legend(draw, zip(PALETTE, ("Battery ROI", "Gap ROI", "Right/bottom edge")), 930)
    image.save(OUT / "01_representative_time.png")


def psd_figure(name, title, subtitle, panels, legend_items, iqr=False, fmax=8.9):
    # A fixed numerical display floor keeps zero density off logarithmic axes.
    height = 133 + 286 * len(panels)
    image, draw = page(title, subtitle, height=height)
    plotted = [(caption, [[(freq, 10*np.log10(np.maximum(np.quantile(values, [.25, .5, .75], axis=0), 1e-12)))
                           for freq, values in source] for source in (absolute, normalized)])
               for caption, absolute, normalized in panels]
    y_limits = []
    for j in range(2):
        shown = [db if iqr else db[1] for _, panel in plotted for _, db in panel[j]]
        ymin = math.floor(min(v.min() for v in shown)/10)*10
        ymax = math.ceil(max(v.max() for v in shown)/10)*10
        y_limits.append((ymin, max(ymin+10, ymax)))
    for i, (caption, sources) in enumerate(plotted):
        for j, curves in enumerate(sources):
            ymin, ymax = y_limits[j]
            coord = axes(draw, (75 + 700*j, 124 + i*286, 610, 190),
                         range(0, 9, 2), np.linspace(ymin, ymax, 5), 0, fmax, ymin, ymax,
                         f"{caption} | {'Absolute' if j == 0 else 'Normalized AC shape'}",
                         "PSD (dB re 1 unit squared/Hz)" if j == 0 else "Density (dB re 1/Hz)", "Frequency (Hz)")
            for k, (freq, dB) in enumerate(curves):
                lo, mid, hi = np.clip(dB, ymin, ymax)
                if iqr:
                    coords = coord(freq, lo) + coord(freq[::-1], hi[::-1])
                    shade = tuple(bytes.fromhex(TINT[k][1:]))
                    draw.polygon(coords, fill=(*shade, 117))
            for k, (freq, dB) in enumerate(curves):
                draw.line(coord(freq, np.clip(dB[1], ymin, ymax)), fill=PALETTE[k], width=2)
    legend(draw, legend_items, height-29, spacing=183)
    image.save(OUT / name)


def band_boxes(trial_rows, level, groups, name):
    image, draw = page("Trial-level band power | Battery ROI continuous chroma",
                       "Boxes show median and IQR; whiskers use 1.5 IQR. Dots show trials. Relative y ranges vary by band.",
                       width=1690, height=900)
    codes = ("0_1", "1_3", "3_6", "6_nyq")
    for measure_index, measure in enumerate(("absolute", "relative")):
        values_by_band = [
            [np.asarray([row[f"{measure}_{code}"] for row in trial_rows
                         if row[level] == g and row[f"{measure}_{code}"] is not None]) for g in groups]
            for code in codes]
        if measure == "absolute":
            values_by_band = [[10*np.log10(np.maximum(values, 1e-12)) for values in group] for group in values_by_band]
            values = np.concatenate([v for band in values_by_band for v in band])
            ymin = math.floor(values.min()/10)*10
            ymax = math.ceil(values.max()/10)*10
        else:
            values_by_band = [[100*values for values in group] for group in values_by_band]
            ymin = 0
        for i, (band, values_by_group) in enumerate(zip(LABELS, values_by_band)):
            if measure == "relative":
                ymax = max(10, math.ceil(max(v.max() for v in values_by_group if len(v))/10)*10)
            x, y, w, h = (54 + 419*i, 124 + measure_index*387, 355, 260)
            coord = axes(draw, (x, y, w, h), [], np.linspace(ymin, ymax, 5),
                         -.5, len(groups)-.5, ymin, ymax, band,
                         "Band power (dB re 1 unit squared)" if measure_index == 0 else "% of full native AC power",
                         "")
            for j, (g, values) in enumerate(zip(groups, values_by_group)):
                if not len(values):
                    continue
                if measure_index == 0:
                    assert values.max() <= ymax
                values = np.clip(values, ymin, ymax)
                a, med, b = np.quantile(values, [.25, .50, .75])
                selected = values[(values >= a - 1.5*(b-a)) & (values <= b + 1.5*(b-a))]
                x_center = coord([j], [0])[0][0]
                jitter = ((np.arange(len(values))*17 % 19)/18-.5)*.31
                for xx, yy in coord(j + jitter, values):
                    draw.ellipse((xx-1, yy-1, xx+1, yy+1), fill="#c9d3dd")
                draw.line(coord([j, j], [selected.min(), selected.max()]), fill=PALETTE[j], width=2)
                box_xy = coord([j-.18, j+.18], [b, a])
                draw.rectangle((*box_xy[0], *box_xy[1]), fill="#eaf0f7", outline=PALETTE[j], width=2)
                draw.line(coord([j-.18, j+.18], [med, med]), fill=PALETTE[j], width=3)
                draw.text((x_center, y+h+9), g, fill=INK, font=font(11), anchor="mt")
                draw.text((x_center, y+h+28), f"n={len(values)}", fill=INK, font=font(10), anchor="mt")
    image.save(OUT / name)


def make_figures(trials, records, shared, stats):
    samples = [(kind, stats["example_trials"][kind]) for kind in ("CR2032", "Quarter", "Empty")]
    time_figure(trials, samples)
    f = (shared[1:] + shared[:-1])/2
    items = list(trials.values())

    def native(column, mode):
        return [(trials[key]["f"][1:], trials[key][mode][None, 1:, column]) for name, key in samples]

    def aggregate(column, mode, included):
        select = [record[mode][:, column] for record in items if included(record)
                  and (mode != "align_shape" or record["power"][column] > POWER_FLOOR)]
        return f, np.asarray(select)

    psd_figure("02_representative_spectra.png", "Representative single-sided Battery ROI spectra",
               "Continuous chroma; native Hz grids; same three development trials as the time panels.",
               [("Native frequencies", native(3, "psd"), native(3, "shape"))],
               list(zip(PALETTE, [kind for kind, _ in samples])), fmax=9.15)

    for group_field, groups, filename, title, shade in (
            ("class", CLASSES, "03_class_aggregate.png", "Class spectra | Battery ROI continuous chroma", True),
            ("type", TYPES, "04_specimen_spectra.png", "Seven-type spectra | Battery ROI continuous chroma", False)):
        panels = [("Group median",
                   [aggregate(3, "align", lambda r: r[group_field] == g) for g in groups],
                   [aggregate(3, "align_shape", lambda r: r[group_field] == g) for g in groups])]
        caption = "Lines are trial medians; shading shows the pointwise interquartile range." if shade else "Lines are trial medians. Each object type is one repeatedly scanned specimen."
        psd_figure(filename, title, caption, panels, list(zip(PALETTE, groups)), iqr=shade)

    battery_rows = [row for row in records if row["feature"] == "battery_cool_chroma"]
    band_boxes(battery_rows, "class", CLASSES, "05_band_power_by_class.png")
    band_boxes(battery_rows, "specimen_type", TYPES, "06_band_power_by_type.png")

    for metrics, filename, title, label in (
            ([3, 5, 7], "07_spatial_roi_spectra.png", "Battery ROI, Gap and Edge spectra",
             ("Battery ROI", "Gap ROI", "Right/bottom edge")),
            ([2, 3], "08_area_vs_chroma.png", "Binary color area vs. continuous chroma",
             ("HSV binary area", "Continuous chroma"))):
        panels = [(g, [aggregate(col, "align", lambda r: r["class"] == g) for col in metrics],
                   [aggregate(col, "align_shape", lambda r: r["class"] == g) for col in metrics]) for g in CLASSES]
        psd_figure(filename, title, "Development medians on the same energy-preserving 0.1 Hz grid.",
                   panels, list(zip(PALETTE, label)))
