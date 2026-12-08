"""Development-only classification figures and representative error cases."""

import numpy as np

from diagnostics.phase2a.run import font
from diagnostics.phase3a.figures import INK, PALETTE, axes, legend, page

PRIMARY = ("M0", "M1", "M2", "M2S", "M3", "M4")
METRICS = ("coin_fpr", "empty_fpr", "recall")
LABELS = ("Coin FPR", "Empty FPR", "Battery recall")


def bars(out, report, subsets, title, note, filename):
    height = 420 + 270*(len(subsets)-1)
    image, draw = page(title, note, height=height)
    for k, (caption, names) in enumerate(subsets):
        x, y, w, h = 80, 115+270*k, 1290, 170
        a = axes(draw, (x,y,w,h), [], [0,25,50,75,100], -.6,len(names)-.4,0,100,caption,"Percent","")
        for i, name in enumerate(names):
            for j, metric in enumerate(METRICS):
                start = i+.23*(j-1)
                value = 100*report[name][metric]
                p, q = a([start-.10,start+.10],[value,0])
                draw.rectangle((*p,*q), fill=PALETTE[j])
                draw.text(((p[0]+q[0])/2,p[1]-4),f"{value:.1f}",fill=INK,anchor="mb",font=font(12))
            at = a([i],[0])[0][0]
            draw.text((at,y+h+8),name,fill=INK,anchor="mt",font=font(16))
    legend(draw, zip(PALETTE, LABELS), height-45, spacing=192)
    image.save(out/filename)


def roc_and_pr(out, report, curves):
    ticks = np.linspace(0,1,6)
    img, d = page("ROC and precision-recall curves | Development Validation",
                  "Outer out-of-fold scores pooled across grouped folds. Operating thresholds were chosen separately inside each training fold.",
                  height=540)
    for j, (x, y, title, xl, yl, metric) in enumerate((
            ("fpr","recall","ROC", "Overall false-positive rate","Battery recall","roc_auc"),
            ("recall","precision","Precision-recall", "Battery recall","Battery precision","average_precision"))):
        a = axes(d,(76+700*j,125,605,265),ticks,ticks,0,1,0,1,title,yl,xl)
        if x == "fpr":
            d.line(a([0,1],[0,1]),fill="#95a1af")
        else:
            prev = report["M0"]["n_battery"]/sum(report["M0"][k] for k in ("n_battery","n_coin","n_empty"))
            d.line(a([0,1],[prev,prev]),fill="#95a1af")
        for k, name in enumerate(PRIMARY):
            c = curves[name]
            d.line(a(c[x], c[y]),fill=PALETTE[k],width=2)
            d.text((82+700*j+(k%3)*182,443+(k//3)*22),f"{name}: {report[name][metric]:.3f}",fill=PALETTE[k],font=font(14))
    img.save(out/"02_roc_and_pr.png")


def recall_curves(out, report, curves):
    img, d = page("Negative-class FPR versus Battery recall | Development Validation",
                  "Lines sweep pooled outer scores; dots are the distinct inner-trained fold operating points pooled by method.",
                  height=510)
    ticks = np.linspace(0,1,6)
    for j, metric in enumerate(("coin_fpr","empty_fpr")):
        a = axes(d,(76+700*j,125,605,265),ticks,ticks,0,1,0,1,LABELS[j],LABELS[j],"Battery recall")
        for k, name in enumerate(PRIMARY):
            c = curves[name]
            d.line(a(c["recall"], c[metric]),fill=PALETTE[k],width=2)
            x,y = a([report[name]["recall"]],[report[name][metric]])[0]
            d.ellipse((x-5,y-5,x+5,y+5),outline=PALETTE[k],fill="white",width=2)
    legend(d, zip(PALETTE, PRIMARY), 465, spacing=185)
    img.save(out/"03_fpr_vs_recall.png")


def confusion(out, report):
    img, d = page("Confusion matrices | Development Validation",
                  "Outer OOF label counts. Coin and Empty are separate rows of the negative class.", height=665)
    for i, name in enumerate(PRIMARY):
        x,y=50+(i%3)*470, 88+(i//3)*263
        r=report[name]
        d.text((x,y),name,fill=INK,font=font(20))
        for j, label in enumerate(("Pred. negative","Pred. Battery")):
            d.text((x+134+j*130,y+38),label,fill=INK,font=font(14))
        rows = (("Battery",r["fn"],r["tp"]),("Coin",r["coin_tn"],r["coin_fp"]),("Empty",r["empty_tn"],r["empty_fp"]))
        for k, (label, *values) in enumerate(rows):
            yy=y+64+k*49
            d.text((x,yy+15),label,fill=INK,font=font(16))
            for j, val in enumerate(values):
                xx=x+130+j*130
                error=(k==0 and j==0) or (k!=0 and j==1)
                d.rectangle((xx,yy,xx+114,yy+40),fill="#f0d4cb" if error else "#d6e6f4")
                d.text((xx+57,yy+20),str(val),fill=INK,anchor="mm",font=font(19))
    img.save(out/"04_confusion_matrices.png")


def error_cases(out, predictions, dev):
    cases = []
    for method in ("M0", "M3"):
        for label, predicted in (("Coin",1),("Empty",1),("Battery",0)):
            errors = sorted((r for r in predictions if r["method"]==method and r["class"]==label
                             and r["predict_battery"]==predicted),
                            key=lambda r: (abs(r["score"]-r["threshold"]), r["video_id"]))
            if errors:
                case=errors[len(errors)//2]
                cases.append({**case,"error_type": f"{label} {'FP' if predicted else 'FN'}",
                              "available_in_group": len(errors)})
    img, d = page("Representative errors | Development Validation",
                  "Median absolute decision margin within each available error category. Shaded window is used in the feature comparisons.",
                  height=142+235*max(1,(len(cases)+1)//2))
    if not cases:
        d.text((30,100),"No errors in the requested examples.",fill=INK,font=font(22))
    else:
        ymax=max(5,5*np.ceil(max(dev[r["video_id"]][:,[4,6]].max()*100 for r in cases)/5))
        for i,r in enumerate(cases):
            x,y=74+(i%2)*703, 117+(i//2)*235
            a=axes(d,(x,y,603,126),range(0,11,2),np.linspace(0,ymax,4),0,10,0,ymax,
                   f'{r["method"]} | {r["error_type"]} | {r["specimen_type"]}',
                   "Chroma (% of full scale)","Clip time (s)")
            seq=dev[r["video_id"]]
            d.rectangle((*a([seq[15,0]],[ymax])[0],*a([seq[-16,0]],[0])[0]),fill="#edf3f8")
            for k,col in enumerate((4,6)):
                d.line(a(seq[:,0],seq[:,col]*100),fill=PALETTE[k],width=2)
            d.text((x,y+174),f'OOF score {r["score"]:.3f}, fold threshold {r["threshold"]:.3f} | {r["video_id"]}',fill=INK,font=font(13))
    legend(d, zip(PALETTE, ("Battery ROI","Gap ROI")), img.height-35)
    img.save(out/"07_representative_errors.png")
    return cases or [{"method":"","video_id":"","error_type":"No errors in selected sets","available_in_group":0}]


def make_figures(out, report, curves, predictions, dev, shortlist, refits):
    bars(out,report,[("Primary methods and spatial MA combination", PRIMARY)],
         "Classification rates | Development Validation",
         "Grouped outer predictions at thresholds selected inside the training folds.", "01_performance_rates.png")
    roc_and_pr(out,report,curves)
    recall_curves(out,report,curves)
    confusion(out,report)
    bars(out,report,[("Moving Average",("M2-5","M2-9","M2S-5","M2S-9")),
                     ("Complementary Hamming FIR bank",("M3-21","M3-31"))],
         "Filter length comparison | Development Validation",
         "Same fully supported input centers and outer validation assignments for each variant.", "05_filter_lengths.png")
    bars(out,report,[("Additional candidate measured against the 21-tap reference",
                      ("M3-21","M3+low","M3+high_low"))],
         "One-at-a-time FIR feature ablations | Development Validation",
         "The added columns are absolute low-band energy or the high-to-low energy ratio.", "06_ablation.png")
    best=shortlist[0]["method"]
    img,d=page("Candidate selection checkpoint | Development Validation",
               "Review before unlocking any held-out evaluation. OOF performance and full-development refit thresholds are separate.",
               height=430)
    d.text((35,91),f"Recommended for review: {best} ({refits[best]['variant']})",fill=INK,font=font(24))
    for i,r in enumerate(shortlist):
        name=r["method"]; f=refits[name]
        d.text((42,144+i*39),
               f"{i+1}. {name}   Coin FPR {r['coin_fpr']:.1%}   Empty FPR {r['empty_fpr']:.1%}   Recall {r['recall']:.1%}"
               f"   |   Refit {f['variant']}   C={f['c']:g}   threshold={f['threshold']:.5f}",
               fill=INK,font=font(17))
    d.text((42,369),"No tested method met all prespecified success criteria.",fill=INK,font=font(17))
    d.text((42,396),"At 95% pooled OOF recall the M0 reference had fewer Coin false positives than the alternatives.",
           fill=INK,font=font(15))
    img.save(out/"08_candidate_review.png")
    return error_cases(out,predictions,dev)
