"""Generate English baseline and student-bank verification figures."""

import math

import numpy as np

from diagnostics.phase2a.run import font
from diagnostics.phase3a.figures import axes, legend, page, INK, PALETTE


def draw_baseline(development, examples, fs_values, moving_average, causal, response, timing, out, settings):
    fs = settings["illustrative_sample_rate_hz"]
    lengths = settings["moving_average_lengths"]
    f = np.linspace(0, fs/2, 1601)
    image, d = page("Moving Average FIR | theoretical impulse and frequency responses",
                    "Theoretical curves at 18 Hz. Phase is principal phase and is undefined at response zeros.", height=840)
    taps_axis = axes(d, (75, 135, 595, 200), range(0, 22, 5), np.arange(0, .41, .1),
                     0, 21, 0, .4, "Impulse responses", "Coefficient", "Tap index")
    mag_axis = axes(d, (780, 135, 595, 200), range(0, 10, 1), np.arange(0, 1.01, .25),
                    0, 9, 0, 1, "Magnitude responses", "Gain", "Frequency (Hz)")
    phase_axis = axes(d, (75, 455, 1300, 220), range(0, 10, 1), [-180, -90, 0, 90, 180],
                      0, 9, -180, 180, "Phase responses", "Phase (degrees)", "Frequency (Hz)")
    for i, m in enumerate(lengths):
        h = moving_average(m)
        color = PALETTE[i]
        for k, value in enumerate(h):
            points = taps_axis([k+.12*i, k+.12*i], [0, value])
            d.line(points, fill=color, width=1)
            x, y = points[-1]
            d.ellipse((x-2, y-2, x+2, y+2), fill=color)
        z = response(h, fs, f)
        d.line(mag_axis(f, np.abs(z)), fill=color, width=2)
        phase = np.angle(z, deg=True)
        for k in range(1, len(f)):
            if abs(phase[k]-phase[k-1]) < 90 and min(abs(z[k]), abs(z[k-1])) > .002:
                d.line(phase_axis(f[k-1:k+1], phase[k-1:k+1]), fill=color, width=2)
    legend(d, zip(PALETTE, (f"{m} taps" for m in lengths)), 773)
    image.save(out / "01_moving_average_response.png")

    length = settings["display_example_length"]
    image, d = page("Development examples | raw vs. causal Moving Average",
                    f"Battery ROI chroma; illustrative {length}-tap FIR. Curves use the actual output clock and show the causal delay.",
                    height=1000)
    selected = [(kind, development[examples[kind]["example_video_id"]], examples[kind]["example_video_id"])
                for kind in ("CR2032", "Quarter", "Empty")]
    vmax = math.ceil(max(v[:, 4].max() for _, v, _ in selected)*100/5)*5
    for i, (kind, seq, key) in enumerate(selected):
        dt = 1/fs_values[key]
        t = seq[:, 0]
        signal = seq[:, 4]
        filtered = causal(signal, moving_average(length))
        y0 = 127 + i*262
        coord = axes(d, (80, y0, 1290, 175), range(0, 11), np.linspace(0, vmax, 5),
                     0, 10, 0, vmax, f"{kind} | {key}", "Chroma (% of full scale)", "Time from clip start (s)")
        end = (length-1)*dt
        d.rectangle((*coord([0], [vmax])[0], *coord([end], [0])[0]), fill=(246, 216, 166, 95))
        d.line(coord(t, signal*100), fill=PALETTE[0], width=2)
        d.line(coord(t, filtered*100), fill=PALETTE[1], width=2)
    legend(d, zip(PALETTE, ("Raw", "Causal output")), 930, spacing=160)
    d.text((395, 931), "Shaded interval: incomplete input history; excluded from paired metrics.", fill=INK, font=font(15))
    image.save(out / "02_development_raw_vs_filtered.png")

    image, d = page("Tap count, selectivity and usable output",
                    "Moving Average first null is f_s/M at 18 Hz. Support ranges use actual development clip lengths.",
                    height=520)
    max_delay = max(r["delay_max_seconds"] for r in timing)
    xmin, xmax = 0, math.ceil(max_delay*2)/2
    left = axes(d, (80, 125, 600, 265), np.arange(0, xmax+.01, .25), np.arange(0, 7, 1),
                xmin, xmax, 0, 6.5, "Moving Average selectivity", "First null (Hz)", "Group delay (s)")
    right = axes(d, (790, 125, 580, 265), np.arange(0, xmax+.01, .25), np.arange(100, 171, 10),
                 xmin, xmax, 100, 170, "Full-support samples vs. delay", "Frame count", "Group delay (s)")
    for r in timing:
        delay = (r["delay_min_seconds"] + r["delay_max_seconds"])/2
        m = r["taps"]
        if m in lengths:
            x, y = left([delay], [r["ma_first_null_hz_at_reference_fs"]])[0]
            d.ellipse((x-4, y-4, x+4, y+4), fill=PALETTE[0])
            d.text((x+7, y-12), str(m), fill=INK, font=font(14))
        lo, hi = r["stable_frames_min"], r["stable_frames_max"]
        color = PALETTE[1] if m in settings["student_bank_lengths"] else PALETTE[0]
        line = right([delay, delay], [lo, hi])
        d.line(line, fill=color, width=4)
        x, y = line[0]
        d.text((x+6, y+4), str(m), fill=INK, font=font(14))
    d.text((80, 465), "Labels are tap counts. Orange support ranges include student-bank candidates; only timing was evaluated for them.",
           fill=INK, font=font(15))
    image.save(out / "03_support_delay_tradeoff.png")


def draw_bank_response(taps_by_length, fs, response, out):
    image, d = page("Student filter bank | theoretical impulse and magnitude responses",
                    "The same-length low, mid, and high channels are independently checked for reconstruction.",
                    height=145+260*len(taps_by_length))
    f = np.linspace(0, fs/2, 1601)
    for i, (length, taps) in enumerate(taps_by_length):
        y = 127+i*260
        extent = max(.1, float(np.max(np.abs(taps)))*1.05)
        k_axis = axes(d, (75, y, 590, 160), np.linspace(0, length-1, 5), np.linspace(-extent, extent, 3),
                      0, length-1, -extent, extent, f"{length} taps | impulse", "Coefficient", "Tap index")
        mag = np.stack([np.abs(response(h, fs, f)) for h in taps])
        top = max(1.25, mag.max()*1.05)
        f_axis = axes(d, (780, y, 595, 160), range(0, 10), np.linspace(0, top, 5),
                      0, fs/2, 0, top, f"{length} taps | magnitude", "Gain", "Frequency (Hz)")
        for j, h in enumerate(taps):
            d.line(k_axis(np.arange(length), h), fill=PALETTE[j], width=2)
            d.line(f_axis(f, mag[j]), fill=PALETTE[j], width=2)
    legend(d, zip(PALETTE, ("Low", "Mid", "High")), 100 + 260*len(taps_by_length))
    image.save(out / "student_bank_theoretical_responses.png")


def draw_bank_phase(taps_by_length, fs, response, out):
    image, d = page("Hamming FIR bank | phase and group delay",
                    "Phase wraps at +/-180 degrees. Points near a zero or across a sign change are omitted from group delay.",
                    height=740)
    f = np.linspace(0, fs/2, 1601)
    dw = 2*np.pi*(f[1]-f[0])/fs
    for i, (length, taps) in enumerate(taps_by_length):
        y = 125+i*275
        delay = (length-1)/2
        a = axes(d, (75, y, 595, 170), range(10), [-180, -90, 0, 90, 180],
                 0, fs/2, -180, 180, f"{length} taps | principal phase", "Phase (degrees)", "Frequency (Hz)")
        b = axes(d, (780, y, 595, 170), range(10), [0, 5, 10, 15, 20],
                 0, fs/2, 0, 20, f"{length} taps | group delay", "Delay (samples)", "Frequency (Hz)")
        for j, h in enumerate(taps):
            z = response(h, fs, f)
            phase = np.angle(z, deg=True)
            residual = (z * np.exp(2j*np.pi*f*delay/fs)).real
            gd = -np.angle(z[1:]*z[:-1].conj())/dw
            mask = (np.minimum(abs(z[1:]), abs(z[:-1])) > 1e-3) & (residual[1:]*residual[:-1] > 0)
            for k in np.flatnonzero(mask):
                if abs(phase[k]-phase[k+1]) < 90:
                    d.line(a(f[k:k+2], phase[k:k+2]), fill=PALETTE[j], width=2)
                d.line(b(f[k:k+2], [gd[k], gd[k]]), fill=PALETTE[j], width=2)
    legend(d, zip(PALETTE, ("Low", "Band", "High")), 680)
    d.text((635, 681), "Channel delay curves overlap wherever their phase is well defined.", fill=INK, font=font(14))
    image.save(out / "student_bank_phase_delay.png")


def draw_bank_examples(examples, out):
    image, d = page("Development signals | causal Hamming filter bank",
                    "Battery ROI continuous chroma. Examples were selected in Phase 2B. Curves are shown on the causal output clock.",
                    height=995)
    by_pair = {(kind, m): (key, fs, t, raw, filtered) for kind, key, m, fs, t, raw, filtered in examples}
    assert len(by_pair) == 6
    ymin = min(-5, 5*math.floor(20*min(x[-1].min() for x in by_pair.values())))
    ymax = 5*math.ceil(20*max(max(x[-1].max(), x[-2].max()) for x in by_pair.values()))
    for i, label in enumerate(("CR2032", "Quarter", "Empty")):
        for j, m in enumerate((21, 31)):
            _, fs, t, raw, filtered = by_pair[label, m]
            a = axes(d, (75+700*j, 125+i*263, 610, 173), range(0, 11, 2), np.arange(ymin, ymax+1, 5),
                     0, 10, ymin, ymax, f"{label} | {m} taps", "Chroma (% of full scale)", "Time from clip start (s)")
            d.rectangle((*a([0], [ymax])[0], *a([(m-1)/fs], [ymin])[0]), fill=(246, 216, 166, 95))
            for k, signal in enumerate((raw, *filtered)):
                d.line(a(t, signal*100), fill=PALETTE[k], width=2)
    legend(d, zip(PALETTE, ("Raw", "Low", "Band", "High")), 936, spacing=155)
    d.text((720, 936), "Shaded: incomplete input history.", fill=INK, font=font(15))
    image.save(out / "student_bank_development_signals.png")


def draw_bank_comparison(records, lengths, out):
    """Plot the supplied bank's development outputs; run only after student design."""
    data = [r for r in records if r["feature"] == "battery_cool_chroma"]
    classes, bands = ("Battery", "Coin", "Empty"), ("low", "mid", "high")
    to_db = lambda values: 10*np.log10(np.maximum(values, 1e-14))
    extent = []
    for band in bands:
        values = to_db([row[k] for row in data for k in (f"fft_{band}_power", f"fir_{band}_energy")])
        bottom, top = 10*math.floor(values.min()/10), 10*math.ceil(values.max()/10)
        extent.append((bottom, max(top, bottom+10)))
    dist, dd = page("Student filter bank | development energy distributions",
                    "Battery ROI chroma; class medians, interquartile ranges and individual trials.",
                    height=160 + 247*len(lengths))
    scatter, sd = page("Student filter bank | direct FFT power vs. FIR output energy",
                       "Same fully supported input centers. The diagonal indicates numerical equality, not an expected identity.",
                       height=160 + 247*len(lengths))
    for i, length in enumerate(lengths):
        for j, band in enumerate(bands):
            ymin, ymax = extent[j]
            tick = np.linspace(ymin, ymax, 5)
            left, top, width, height = 70+j*457, 115+i*247, 400, 150
            title = f"{length} taps | {band.capitalize()} band"
            a = axes(dd, (left, top, width, height), [], tick, -.5, 2.5, ymin, ymax,
                     title, "FIR energy (dB re 1 unit squared)", "")
            b = axes(sd, (left, top, width, height), tick, tick, ymin, ymax, ymin, ymax,
                     title, "FIR energy (dB)", "Direct FFT power (dB re 1 unit squared)")
            sd.line(b([ymin, ymax], [ymin, ymax]), fill="#8494a2")
            for k, label in enumerate(classes):
                group = [r for r in data if r["class"] == label and r["taps"] == length]
                direct = to_db([r[f"fft_{band}_power"] for r in group])
                fir = to_db([r[f"fir_{band}_energy"] for r in group])
                q1, mid, q3 = np.quantile(fir, [.25, .5, .75])
                jitter = ((np.arange(len(group))*17 % 19)/18-.5)*.40
                for x, y in a(k+jitter, fir):
                    dd.ellipse((x-1, y-1, x+1, y+1), fill="#bcc7d4")
                p, q = a([k-.20, k+.20], [q3, q1])
                dd.rectangle((*p, *q), outline=PALETTE[k], width=2)
                dd.line(a([k-.20, k+.20], [mid, mid]), fill=PALETTE[k], width=3)
                x = a([k], [ymin])[0][0]
                dd.text((x, top+height+8), label, fill=INK, anchor="mt", font=font(14))
                for x, y in b(direct, fir):
                    sd.ellipse((x-1, y-1, x+1, y+1), fill=PALETTE[k])
    legend(sd, zip(PALETTE, classes), 118+247*len(lengths))
    dist.save(out / "student_bank_energy_distributions.png")
    scatter.save(out / "student_bank_fft_comparison.png")
