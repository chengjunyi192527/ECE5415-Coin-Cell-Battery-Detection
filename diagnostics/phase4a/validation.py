"""Development-only grouped logistic regression and binary metrics."""

from collections import defaultdict

import numpy as np

CLASSES = ("Battery", "Coin", "Empty")


def grouped_folds(labels, groups, k):
    """Greedy class-balanced assignment for this label-homogeneous group manifest."""
    result = np.full(len(labels), -1, dtype=int)
    counts = np.zeros((len(CLASSES), k), dtype=int)
    by_group = defaultdict(list)
    for i, group in enumerate(groups):
        by_group[group].append(i)
    for c, label in enumerate(CLASSES):
        eligible = []
        for group, indices in by_group.items():
            if labels[indices[0]] == label:
                assert np.all(labels[indices] == label)
                eligible.append((group, indices))
        for group, indices in sorted(eligible, key=lambda p: (-len(p[1]), p[0])):
            fold = min(range(k), key=lambda f: (counts[c, f], counts[:, f].sum(), f))
            result[indices] = fold
            counts[c, fold] += len(indices)
    assert np.all(result >= 0) and np.all(counts > 0)
    assert all(len(set(result[indices])) == 1 for indices in by_group.values())
    return result


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z, -50, 50)))


def fit_logistic(x, target, c):
    """L2-penalized summed binary log loss, with an unpenalized intercept."""
    location = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.
    matrix = np.column_stack([np.ones(len(x)), (x-location)/scale])
    parameters = np.zeros(matrix.shape[1])
    penalty = np.full(len(parameters), 1/c)
    penalty[0] = 0

    def loss(w):
        scores = matrix @ w
        return float(np.sum(np.logaddexp(0, scores) - target*scores) + .5*np.sum(penalty*w*w))

    for _ in range(100):
        p = sigmoid(matrix @ parameters)
        grad = matrix.T @ (p-target) + penalty*parameters
        if np.max(np.abs(grad)) < 1e-7:
            break
        hessian = (matrix.T*(p*(1-p))) @ matrix + np.diag(penalty)
        step = np.linalg.solve(hessian, grad)
        current = loss(parameters)
        rate = 1.
        while loss(parameters-rate*step) > current - 1e-4*rate*float(grad@step) + 1e-12:
            rate *= .5
            if rate < 2**-30:
                raise RuntimeError("Logistic line search failed.")
        parameters -= rate*step
    else:
        raise RuntimeError("Logistic regression did not converge.")
    return {"mean": location, "std": scale, "intercept": float(parameters[0]), "weights": parameters[1:]}


def score(model, x):
    return sigmoid((x-model["mean"])/model["std"] @ model["weights"] + model["intercept"])


def sweep(labels, scores):
    """Group ties at one score cut; include the predict-none endpoint."""
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    labels = labels[order]
    ends = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s)-1]
    cumulative = {label: np.r_[0, np.cumsum(labels == label)[ends]] for label in CLASSES}
    totals = {label: int(np.count_nonzero(labels == label)) for label in CLASSES}
    assert all(totals.values())
    tp, cfp, efp = (cumulative[k] for k in CLASSES)
    recall = tp/totals["Battery"]
    fp = cfp+efp
    fpr = fp/(totals["Coin"]+totals["Empty"])
    precision = np.divide(tp, tp+fp, out=np.ones(tp.shape, dtype=float), where=tp+fp > 0)
    return {"threshold": np.r_[np.inf, s[ends]], "recall": recall, "precision": precision,
            "fpr": fpr, "coin_fpr": cfp/totals["Coin"], "empty_fpr": efp/totals["Empty"]}


def operating_point(labels, scores, target):
    curve = sweep(labels, scores)
    i = int(np.flatnonzero(curve["recall"] >= target-1e-12)[0])
    return {key: float(v[i]) for key, v in curve.items()}


def auc_and_ap(curve):
    r = curve["recall"]
    a = float(np.sum(np.diff(curve["fpr"])*(r[:-1]+r[1:])/2))
    ap = float(np.sum(np.diff(r)*curve["precision"][1:]))
    return a, ap


def metrics(labels, prediction, scores):
    positive = labels == "Battery"
    coin, empty = labels == "Coin", labels == "Empty"
    tp, fn = (int(np.count_nonzero(positive & mask)) for mask in (prediction, ~prediction))
    cfp, efp = (int(np.count_nonzero(mask & prediction)) for mask in (coin, empty))
    nc, ne = int(coin.sum()), int(empty.sum())
    fp, tn = cfp+efp, nc+ne-cfp-efp
    roc, ap = auc_and_ap(sweep(labels, scores))
    return {"n_battery": tp+fn, "n_coin": nc, "n_empty": ne, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "coin_fp": cfp, "coin_tn": nc-cfp, "empty_fp": efp, "empty_tn": ne-efp,
            "coin_fpr": cfp/nc, "empty_fpr": efp/ne, "recall": tp/(tp+fn),
            "precision": tp/max(tp+fp, 1), "f1": 2*tp/max(2*tp+fn+fp, 1),
            "accuracy": (tp+tn)/len(labels), "roc_auc": roc, "average_precision": ap}


def tune(x, labels, inner, c_grid, target, taps):
    truth = (labels == "Battery").astype(float)
    candidates = []
    for c in c_grid:
        predicted = np.full(len(labels), np.nan)
        for fold in range(int(inner.max())+1):
            val = inner == fold
            m = fit_logistic(x[~val], truth[~val], c)
            predicted[val] = score(m, x[val])
        assert np.isfinite(predicted).all()
        point = operating_point(labels, predicted, target)
        _, ap = auc_and_ap(sweep(labels, predicted))
        decision = (point["coin_fpr"], point["empty_fpr"], -point["recall"], -ap, c, taps)
        candidates.append({"c": c, "inner": point, "inner_ap": ap, "decision_key": decision})
    return min(candidates, key=lambda fit: fit["decision_key"]), candidates


def self_check():
    labels = np.array(["Battery","Coin","Battery","Empty"])
    s = np.array([.8,.5,.5,.2])
    p = operating_point(labels, s, 1)
    assert p["threshold"] == .5 and p["coin_fpr"] == 1 and p["empty_fpr"] == 0
    a, ap = auc_and_ap(sweep(labels, s))
    assert abs(a-.875) < 1e-12 and abs(ap-5/6) < 1e-12
    model = fit_logistic(np.ones((4, 1)), np.array([1., 0, 0, 0]), 1.)
    assert np.allclose(score(model, np.ones((1,1))), [.25])
    x = np.arange(8.)[:, None]
    model = fit_logistic(x, (x[:, 0] >= 4).astype(float), .1)
    assert np.all(np.diff(score(model, x)) > 0)
