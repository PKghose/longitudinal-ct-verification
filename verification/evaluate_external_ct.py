"""Evaluate source-trained CNN and ViT on external RECIST comparison pairs."""

import argparse
import json

import numpy as np
from PIL import Image

from external_ct_pixels import crop_path
from external_longitudinal import OUT, read_rows
from run_longitudinal_models import OUT as PILOT_OUT, train_scoped


def metrics(rows, key):
    observed = np.array([int(row["target"]) for row in rows])
    predicted = np.array([int(row[key]) for row in rows])
    by_class = [int(((observed == label) & (predicted == label)).sum()) for label in (0, 1)]
    totals = [int((observed == label).sum()) for label in (0, 1)]
    return {
        "correct": sum(by_class), "pairs": len(rows),
        "growth_correct": by_class[1], "growth_total": totals[1],
        "no_growth_correct": by_class[0], "no_growth_total": totals[0],
        "balanced_accuracy": float(np.mean(np.divide(by_class, totals))) if all(totals) else None,
    }


def paired_gain(rows, full, control):
    patients = sorted({row["patient"] for row in rows})
    counts = np.zeros((len(patients), 2, 2), dtype=int)
    patient_index = {patient: i for i, patient in enumerate(patients)}
    for row, prediction, baseline in zip(rows, full, control):
        target = int(row["target"])
        cell = counts[patient_index[row["patient"]], target]
        cell[0] += int(prediction == target) - int(baseline == target)
        cell[1] += 1
    rng = np.random.default_rng(231)
    sampled = counts[rng.integers(len(patients), size=(5000, len(patients)))].sum(axis=1)
    valid = sampled[(sampled[:, :, 1] > 0).all(axis=1)]
    observed = counts.sum(axis=0)
    if not len(valid):
        return None
    improvement = (valid[:, :, 0] / valid[:, :, 1]).mean(axis=1)
    return {
        "balanced_accuracy_difference": float(np.mean(observed[:, 0] / observed[:, 1])),
        "patient_bootstrap_percentile_interval": np.quantile(improvement, [.025, .975]).tolist(),
        "draws_with_both_classes": len(valid),
    }


def shrinkage_check(rows, cases):
    index = {(row["patient"], row["region"], row["lesion"],
              row["current_date"], row["prior_date"]): row for row in rows}
    verdicts = []
    for case in cases:
        patient, region, lesion = case["track"]
        key = patient, region, lesion, case["current"]["study_date"]
        results = []
        for lookup in ("shrinkage_prior", "no_shrinkage_prior"):
            row = index.get((*key, case[lookup]["study_date"]))
            if row is None:
                break
            prior, current = float(row["pred_prior_mm"]), float(row["pred_current_mm"])
            results.append(prior - current >= max(2, .25 * prior))
        if len(results) == 2:
            verdicts.append((patient, results == [True, False]))
    return {"cases": len(verdicts), "patients": len({patient for patient, _ in verdicts}),
            "both_comparisons_correct": sum(correct for _, correct in verdicts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", default=18, type=int)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    references = json.loads((OUT / "pairs.json").read_text())
    pairs = []
    for row in references:
        prior, current = row["prior"], row["current"]
        paths = [crop_path(mark) for mark in (prior, current)]
        if not all(path.is_file() for path in paths):
            continue
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(np.array(image))
        pairs.append((dict(patient=current["patient_id"], region=current["region"],
                           lesion=current["lesion_label_alias"], prior_date=prior["study_date"],
                           current_date=current["study_date"], target=int(row["growth"]),
                           prior_mm=prior["mm"], current_mm=current["mm"]),
                      np.stack(images)))
    if not pairs or (len(pairs) != len(references) and not args.allow_partial):
        raise SystemExit(f"Prepared {len(pairs)}/{len(references)} pairs")
    observed = [row for row, _ in pairs]
    summary = {"pairs": len(pairs), "expected_pairs": len(references),
               "patients": len({row["patient"] for row in observed}), "models": [],
               "always_no_growth": metrics([{**row, "predict": 0} for row in observed], "predict")}
    source = json.loads((PILOT_OUT / "cases.json").read_text())
    shrinkage_cases = json.loads((OUT / "shrinkage_cases.json").read_text())
    for mode in ("scoped", "measurement"):
        train_scoped(source, args.epochs, measure=mode == "measurement", external=(pairs, OUT))
        rows = read_rows(OUT / f"{mode}_predictions.csv")
        for model, seed in sorted({(row["model"], row["seed"]) for row in rows}):
            matched = [row for row in rows if (row["model"], row["seed"]) == (model, seed)]
            result = {"mode": mode, "model": model, "seed": int(seed),
                      "both_images": metrics(matched, "prediction"),
                      "current_only": metrics(matched, "current_only"),
                      "paired_gain_over_current_only": paired_gain(
                          matched, [int(row["prediction"]) for row in matched],
                          [int(row["current_only"]) for row in matched])}
            if mode == "measurement":
                result["exploratory_fixed_current_shrinkage"] = shrinkage_check(matched, shrinkage_cases)
                estimates = {}
                for row in matched:
                    for visit in ("prior", "current"):
                        key = row["patient"], row["region"], row["lesion"], row[f"{visit}_date"]
                        estimates[key] = abs(float(row[f"pred_{visit}_mm"]) - float(row[f"{visit}_mm"]))
                result["unique_measurement_mae_mm"] = float(np.mean(list(estimates.values())))
                result["unique_measurements"] = len(estimates)
            result["by_region"] = {
                region: metrics([row for row in matched if row["region"] == region], "prediction")
                for region in sorted({row["region"] for row in matched})
            }
            summary["models"].append(result)
    (OUT / "model_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
