"""Scores the locked test set. This was run one time.

All choices were fixed before the test set was opened (results/test/protocol.md).
For the 95% intervals we bootstrap over patients (2,000 resamples).
  Efron & Tibshirani (1993), An Introduction to the Bootstrap.
  Field & Welsh (2007), https://doi.org/10.1111/j.1467-9868.2007.00593.x
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from eval import ece, counts

N_BOOT = 2000


# every number for a single model at threshold t
def _metrics(y, p, t):
    outcome = counts(y, (p >= t).astype(int))
    return {
        "auprc": average_precision_score(y, p),
        "auroc": roc_auc_score(y, p),
        "ece": ece(y, p),
        "found": outcome["found"],
        "malignant": outcome["found"] + outcome["missed"],
        "false_alarms": outcome["false_alarms"],
        "malignant_accuracy": outcome["malignant_accuracy"],
        "benign_accuracy": outcome["benign_accuracy"],
        "malignant_calls_right": outcome["malignant_calls_right"],
    }


# Written with AI (Claude).
def evaluate(repo, out_dir=None, seed=0):
    """Scores the three final models on the test set and writes summary.json and summary.md to out_dir."""
    repo = Path(repo)
    protocol = json.loads((repo / "configs" / "test.json").read_text())
    test, probs, thresholds = _load_test_predictions(repo, protocol)
    y = test.target.values

    # each model's numbers, once more with the images PanDerm may have seen left out
    rows = {name: _metrics(y, probs[name], thresholds[name]) for name in probs}
    australian = test.attribution.fillna("").str.contains("Queensland|Sydney", case=False).values
    for name in probs:
        rows[name]["auprc_without_qld_sydney"] = average_precision_score(y[~australian],
                                                                         probs[name][~australian])

    # the 95% intervals, and how far each model is from E0
    boot, n_patients = _bootstrap(test, probs, seed)
    for name in probs:
        for metric in ("auprc", "auroc"):
            rows[name][f"{metric}_ci95"] = _interval(boot[name][metric])
    diffs = {}
    for name in probs:
        if name == "E0":
            continue
        for metric in ("auprc", "auroc"):
            d = np.array(boot[name][metric]) - np.array(boot["E0"][metric])
            diffs[f"{name} - E0 {metric}"] = {"diff": rows[name][metric] - rows["E0"][metric],
                                              "ci95": _interval(d),
                                              "share_of_resamples_above_0": float((d > 0).mean())}

    result = {"protocol": protocol, "n_images": int(len(y)), "n_melanomas": int(y.sum()),
              "n_patients": n_patients, "n_bootstrap": len(boot["E0"]["auprc"]),
              "models": rows, "differences": diffs}
    if out_dir:
        out_dir = Path(out_dir)
        (out_dir / "summary.json").write_text(json.dumps(result, indent=2, default=float))
        (out_dir / "summary.md").write_text(_markdown(result))
    return result


# loads the test set and the predictions of each model, with the images in the same order
def _load_test_predictions(repo, protocol):
    test = pd.read_csv(repo / "splits" / "test_split.csv")[["image_name", "patient_id", "target"]]
    attribution = pd.read_csv(repo / "splits" / "isic2020_attribution.csv")[["image_name", "attribution"]]
    test = test.merge(attribution, on="image_name", how="left")

    probs, thresholds = {}, {}
    for name, model in protocol["models"].items():
        c = model["config"]
        run = f"{c['experiment']}_{c['depth']}_final_s{c['seed']}" + (f"_{c['tag']}" if c.get("tag") else "")
        preds = pd.read_csv(repo / "results" / "test" / run / "preds.csv")
        assert len(preds) == len(test) and set(preds.image_name) == set(test.image_name), \
            f"{run}: not the whole test set"
        probs[name] = test[["image_name"]].merge(preds[["image_name", "prob"]], on="image_name").prob.values
        thresholds[name] = model["threshold_80"]
    return test, probs, thresholds


# The bootstrap was written with AI (Claude), following the references at the top.
# Patients are drawn with replacement, and every image of a drawn patient is taken along.
def _bootstrap(test, probs, seed):
    """Gives back the AUPRC and AUROC of each resample, plus the number of patients."""
    y = test.target.values
    rng = np.random.default_rng(seed)
    patients = test.patient_id.values
    images_of = {pid: np.flatnonzero(patients == pid) for pid in np.unique(patients)}
    pids = np.array(list(images_of))

    boot = {name: {"auprc": [], "auroc": []} for name in probs}
    for _ in range(N_BOOT):
        idx = np.concatenate([images_of[pid] for pid in rng.choice(pids, len(pids), replace=True)])
        if y[idx].sum() == 0:          # without a melanoma in the draw, the scores cannot be computed
            continue
        for name in probs:
            boot[name]["auprc"].append(average_precision_score(y[idx], probs[name][idx]))
            boot[name]["auroc"].append(roc_auc_score(y[idx], probs[name][idx]))
    return boot, int(len(pids))


def _interval(values):
    """The percentiles at 2.5% and 97.5%."""
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


# builds the tables that go into summary.md
def _markdown(result):
    lines = [
        f"# Test set (opened once): {result['n_images']} images, {result['n_melanomas']} melanomas, "
        f"{result['n_patients']} patients\n",
        "| Model | AUPRC [95% CI] | AUROC [95% CI] | Found / malignant | False alarms | ECE | "
        "AUPRC w/o Queensland+Sydney |",
        "|---|---|---|---|---|---|---|",
    ]

    for name, model in result["models"].items():
        lines.append(
            f"| {name} | {model['auprc']:.3f} [{model['auprc_ci95'][0]:.3f}, {model['auprc_ci95'][1]:.3f}] | "
            f"{model['auroc']:.3f} [{model['auroc_ci95'][0]:.3f}, {model['auroc_ci95'][1]:.3f}] | "
            f"{model['found']} / {model['malignant']} | {model['false_alarms']} | {model['ece']:.3f} | "
            f"{model['auprc_without_qld_sydney']:.3f} |"
        )

    lines += ["", "| Difference | Value [95% CI] | Resamples above 0 |", "|---|---|---|"]

    for name, diff in result["differences"].items():
        lines.append(
            f"| {name} | {diff['diff']:+.3f} [{diff['ci95'][0]:+.3f}, {diff['ci95'][1]:+.3f}] | "
            f"{100 * diff['share_of_resamples_above_0']:.0f}% |"
        )

    return "\n".join(lines) + "\n"
