"""Offline evidence-retrieval benchmark on public longitudinal annotations."""

import argparse
import csv
import gzip
import json
import math
import random
import re
import struct
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class Outcome:
    case: str
    patient: str
    modality: str
    policy: str
    scenario: str
    expected: bool | None
    proposed: bool
    inferred: bool | None
    correct_evidence: bool
    packets: int
    current: str
    prior: str | None


def number_list(value):
    return tuple(float(item) for item in value.split(","))


def ct_cases(data, split, *, lung_only=True):
    labels = defaultdict(list)
    with (data / "deeplesion_metadata.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            name = row["File_name"]
            if row["Possibly_noisy"] == "0":
                labels[name].append((
                    number_list(row["Measurement_coordinates"]),
                    int(row["Coarse_lesion_type"]),
                ))

    pairs = json.loads((data / f"dls_{split}.json").read_text())
    archive = defaultdict(dict)
    eligible = []
    for pair_id, pair in pairs.items():
        for role in ("source", "target"):
            path = pair[f"{role} recist slice"]
            series, filename = path.split("/")
            xy = tuple(pair[f"{role} recist center"][:2])
            sx, sy, _ = pair[f"{role} spacing"]
            coordinates = pair[f"{role} recist coordinate"]
            diameter = max(math.hypot(sx * (x1 - x2), sy * (y1 - y2))
                           for x1, y1, x2, y2 in (coordinates[:4], coordinates[4:]))
            matches = labels[series + "_" + filename]
            # DeepLesion bookmarks are one-based. DLS positions are zero-based.
            original_coordinates = tuple(coordinate + 1 for coordinate in coordinates)
            distance, label = min((math.dist(original_coordinates, point), label)
                                  for point, label in matches) if matches else (math.inf, -1)
            lung = label == 5 and distance < 0.5
            key = (path, *xy)
            archive[series][key] = (xy, int(Path(filename).stem), diameter, lung)
        # DLS supplies both directions. Use the later exam as the current exam.
        source, target = (pair[f"{role} recist slice"] for role in ("source", "target"))
        source_series = source.split("/")[0]
        target_series = target.split("/")[0]
        patient, current_visit, _ = source_series.split("_")
        prior_patient, prior_visit, _ = target_series.split("_")
        if patient == prior_patient and int(current_visit) > int(prior_visit):
            eligible.append((pair_id, pair, patient, source_series, target_series))

    for pair_id, pair, patient, source_series, target_series in eligible:
        current = (pair["source recist slice"], *pair["source recist center"][:2])
        truth = (pair["target recist slice"], *pair["target recist center"][:2])
        current_item = archive[source_series][current]
        prior_item = archive[target_series][truth]
        if lung_only and not (current_item[3] and prior_item[3]):
            continue
        sx, sy, sz = pair["target spacing"]
        start_slice = int(pair["target"].split("_")[-1].split("-")[0])
        x, y, z = pair["predict target center"]
        candidates = []
        for key, (xy, index, diameter, _) in archive[target_series].items():
            dx, dy = sx * (x - xy[0]), sy * (y - xy[1])
            dz = sz * (start_slice + z - index)
            candidates.append((math.hypot(dx, dy), math.hypot(dx, dy, dz), key, diameter))
        ordered = sorted(candidates)
        yield pair_id, patient, current, truth, current_item[2], ordered


def growth(current, prior):
    # Exploratory threshold for synthetic claims in this study, not a treatment criterion.
    return current - prior >= 2 and current >= 1.25 * prior


def ct_predictions(cases, margin=5, budget=3):
    for pair_id, patient, current, truth, current_diameter, ordered in cases:
        reference = next(item for item in ordered if item[2] == truth)
        ambiguous = len(ordered) > 1 and ordered[1][0] - ordered[0][0] <= margin
        expected = growth(current_diameter, reference[3])
        # Make one correct and one intentionally contradicted draft per case.
        # The verifier scores the same inferred direction against both.
        for policy, count in (
            ("fixed_one", 1), ("fixed_top3", min(budget, len(ordered))),
            ("adaptive_top3", min(budget, len(ordered)) if ambiguous else 1),
            ("adaptive_checked", min(budget, len(ordered)) if ambiguous else 1),
            ("fixed_full_3d", len(ordered)),
        ):
            chosen = min(ordered[:count], key=lambda row: row[1])
            # Exploratory localization check in physical space. This threshold
            # does not use the adjudicated lesion identity or growth label.
            inferred = (None if policy == "adaptive_checked" and chosen[1] > 12
                        else growth(current_diameter, chosen[3]))
            for proposed in (expected, not expected):
                yield Outcome(
                    pair_id, patient, "CT", policy, "ambiguous" if ambiguous else "clear",
                    expected, proposed, inferred,
                    chosen[2] == truth, count, current[0], chosen[2][0],
                )


def xray_predictions(data):
    patients = defaultdict(list)
    with (data / "nih_metadata.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["View Position"] in {"AP", "PA"}:
                patients[row["Patient ID"]].append((
                    int(row["Follow-up #"]), row["View Position"], row["Image Index"],
                    "Effusion" in row["Finding Labels"].split("|"),
                ))
    for patient, visits in sorted(patients.items()):
        if len(visits) < 2 or not any(visit[3] for visit in visits):
            continue
        *priors, current = sorted(visits)
        priors = [prior for prior in reversed(priors) if prior[0] < current[0]]
        if not priors:
            continue
        # The benchmark target is the most recent same-projection prior.
        # An AP/PA mismatch is treated as insufficient by this protocol.
        truth = next((prior for prior in priors if prior[1] == current[1]), None)
        expected = current[3] and not truth[3] if truth is not None else None
        scenario = ("missing_match" if truth is None else
                    "projection_switch" if truth != priors[0] else "same_projection")
        top3 = priors[:3]
        adaptive = next((prior for prior in top3 if prior[1] == current[1]), None)
        adaptive_reads = top3.index(adaptive) + 1 if adaptive else len(top3)
        outcomes = (
            ("fixed_recent", priors[0] if priors[0][1] == current[1] else None, 1),
            ("fixed_top3", adaptive, len(top3)),
            ("adaptive_top3", adaptive, adaptive_reads),
            # The original X-ray matcher already enforces projection and defers.
            ("adaptive_checked", adaptive, adaptive_reads),
            # Projection is already visible in the archive metadata.
            ("fixed_projection", truth, int(truth is not None)),
        )
        for policy, chosen, reads in outcomes:
            inferred = current[3] and not chosen[3] if chosen is not None else None
            for proposed in (False, True):
                yield Outcome(
                    current[2], patient, "X-ray", policy, scenario, expected, proposed,
                    inferred, chosen == truth and truth is not None, reads, current[2],
                    chosen[2] if chosen else None,
                )


def nifti_foreground(path):
    """Count foreground voxels in a binary NIfTI-1 mask."""
    with gzip.open(path, "rb") as file:
        header = file.read(348)
        endian = "<" if struct.unpack_from("<i", header)[0] == 348 else ">"
        if struct.unpack_from(endian + "i", header)[0] != 348:
            raise ValueError(f"Invalid NIfTI header: {path.name}")
        dimensions = struct.unpack_from(endian + "8h", header, 40)
        pixels = struct.unpack_from(endian + "8f", header, 76)
        datatype, bits = struct.unpack_from(endian + "2h", header, 70)
        offset = int(struct.unpack_from(endian + "f", header, 108)[0])
        file.seek(offset)
        size = math.prod(dimensions[1:dimensions[0] + 1])
        payload = file.read(size * (bits // 8))
        if len(payload) != size * (bits // 8):
            raise ValueError(f"Truncated mask: {path.name}")
        if datatype == 2 and bits == 8:
            foreground = len(payload) - payload.count(0)
        else:
            numeric_formats = {4: "h", 8: "i", 16: "f", 64: "d", 256: "b", 512: "H", 768: "I"}
            foreground = sum(value > 0 for (value,) in struct.iter_unpack(
                endian + numeric_formats[datatype], payload))
        return foreground * abs(math.prod(pixels[1:4])) / 1000


def mri_audit(data):
    patients = defaultdict(dict)
    for path in sorted((data / "mri").glob("*_MASK.nii.gz")):
        match = re.fullmatch(r"(P\d+)_T(\d+)_MASK\.nii\.gz", path.name)
        if match:
            patients[match[1]][int(match[2])] = (path.name, nifti_foreground(path))
    rows = []
    for patient, visits in sorted(patients.items()):
        for prior, current in zip(sorted(visits), sorted(visits)[1:]):
            if current != prior + 1:
                continue
            prior_file, prior_ml = visits[prior]
            current_file, current_ml = visits[current]
            rows.append({
                "patient": patient, "prior": prior_file, "current": current_file,
                "prior_ml": round(prior_ml, 4), "current_ml": round(current_ml, 4),
                "delta_ml": round(current_ml - prior_ml, 4),
            })
    return rows


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(rows):
    verifiable = [row for row in rows if row.expected is not None]
    mislabeled = [row for row in verifiable if row.proposed != row.expected]
    correct = [row for row in verifiable if row.proposed == row.expected]
    flags = sum(row.inferred is not None and row.inferred != row.proposed for row in rows)
    true_flags = sum(row.inferred == row.expected for row in mislabeled)
    return {
        "cases": len({row.case for row in rows}), "patients": len({row.patient for row in rows}),
        "verifiable_cases": len({row.case for row in verifiable}),
        "evidence_accuracy": ratio(sum(row.correct_evidence for row in verifiable), len(verifiable)),
        "annotation_error_detection": ratio(true_flags, len(mislabeled)),
        "false_flag_rate": ratio(sum(row.inferred is not None and row.inferred != row.proposed
                                     for row in correct), len(correct)),
        "flag_precision": ratio(true_flags, flags),
        "appropriate_deferral": ratio(sum(row.inferred is None for row in rows if row.expected is None),
                                       len(rows) - len(verifiable)),
        "mean_evidence_packets": ratio(sum(row.packets for row in rows), len(rows)),
    }


def paired_interval(rows, modality, baseline, treatment, metric):
    def score(row):
        return row.correct_evidence if metric == "evidence_accuracy" else row.packets

    block = defaultdict(lambda: [[], []])
    for row in rows:
        if (row.modality == modality and row.policy in (baseline, treatment)
                and row.proposed is False and
                (metric != "evidence_accuracy" or row.expected is not None)):
            block[row.patient][row.policy == treatment].append(score(row))
    units = [(sum(b) - sum(a), len(a)) for a, b in block.values()]
    if not units:
        return None
    rng = random.Random(42)
    distribution = []
    for _ in range(2000):
        sample = rng.choices(units, k=len(units))
        distribution.append(sum(delta for delta, _ in sample) / sum(n for _, n in sample))
    distribution.sort()
    return {
        "difference": sum(delta for delta, _ in units) / sum(n for _, n in units),
        "ci_95": [distribution[49], distribution[1949]], "patient_clusters": len(units),
    }


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DATA.parent / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    validation = list(ct_cases(args.data, "validation"))
    test = list(ct_cases(args.data, "test"))
    overlap = {row[1] for row in validation} & {row[1] for row in test}
    if overlap:
        raise ValueError("CT validation and test include overlapping patients")
    rows = list(ct_predictions(test)) + list(xray_predictions(args.data))
    write_csv(args.out / "predictions.csv", [asdict(row) for row in rows])
    groups = defaultdict(list)
    for row in rows:
        groups[row.modality, row.policy, "all"].append(row)
        groups[row.modality, row.policy, row.scenario].append(row)
    metrics = [{"modality": modality, "policy": policy, "scenario": scenario, **summarize(group)}
               for (modality, policy, scenario), group in sorted(groups.items())]
    write_csv(args.out / "metrics.csv", metrics)
    mri = mri_audit(args.data)
    write_csv(args.out / "mri_mask_audit.csv", mri)
    sensitivity = []
    for split, cases in (("validation", validation), ("test", test)):
        for margin in (0, 5, 10, 20, 40, math.inf):
            selected = [row for row in ct_predictions(cases, margin=margin)
                        if row.policy == "adaptive_top3"]
            sensitivity.append({
                "split": split, "xy_margin_mm": margin,
                "triggered_cases": len({row.case for row in selected if row.scenario == "ambiguous"}),
                **summarize(selected),
            })
    write_csv(args.out / "ct_threshold_sensitivity.csv", sensitivity)
    comparisons = []
    for modality, baseline in (("CT", "fixed_one"), ("CT", "fixed_top3"), ("CT", "fixed_full_3d"),
                               ("X-ray", "fixed_recent"), ("X-ray", "fixed_top3"),
                               ("X-ray", "fixed_projection")):
        comparisons.append({
            "modality": modality, "baseline": baseline,
            **{metric: paired_interval(rows, modality, baseline, "adaptive_top3", metric)
               for metric in ("evidence_accuracy", "mean_evidence_packets")},
        })
    summary = {"ct_validation_pairs": len(validation), "ct_test_pairs": len(test),
               "mri_pairs": len(mri), "mri_patients": len({row["patient"] for row in mri}),
               "comparisons": comparisons}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
