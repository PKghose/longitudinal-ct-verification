"""Learn when to retrieve more evidence and when to defer under a fixed budget."""

import argparse
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmark import DATA, ct_cases, growth, write_csv

BUDGETS = (1.0, 1.25, 1.5, 2.0)
COVERAGES = (0.5, 0.7, 0.8, 0.9, 0.95, 1.0)
SHORTLIST = 3
EVIDENCE_STATES = ("first_supported", "recoverable", "unavailable", "unresolved")


@dataclass(frozen=True)
class State:
    features: tuple
    residual: float
    supported: bool


@dataclass(frozen=True)
class Case:
    identifier: str
    patient: str
    first: State
    after: State
    extra_cost: int
    answerable: bool


def digest(identifier):
    return hashlib.sha256(identifier.encode()).hexdigest()


def make_cases(raw_cases, *, mask_prior=False, mixed_challenge=False, distractor_index=1):
    """Create observable states and hold the adjudication label apart from features."""
    for identifier, patient, _, correct, current_diameter, ordered in raw_cases:
        correct_diameter = next(candidate[3] for candidate in ordered if candidate[2] == correct)
        reference = growth(current_diameter, correct_diameter)
        bucket = int(digest(f"unavailable:{patient}:{identifier}")[:8], 16) % 5
        if (mask_prior or mixed_challenge) and bucket == 0:
            # Simulate a missing target bookmark while retaining a plausible same-series distractor.
            if len(ordered) > 1:
                ordered = [candidate for candidate in ordered if candidate[2] != correct]
        elif (mixed_challenge and bucket in (1, 2) and len(ordered) > distractor_index
                and ordered[0][2] == correct):
            # Put an actual distractor first while leaving the correct candidate reachable.
            ordered = [ordered[distractor_index], *ordered[:distractor_index],
                       *ordered[distractor_index + 1:]]
        shortlist = ordered[:SHORTLIST]
        answerable = any(candidate[2] == correct for candidate in ordered)
        gap = abs(shortlist[1][0] - shortlist[0][0]) if len(shortlist) > 1 else 80.0

        def state(inspected):
            ranked = sorted(inspected, key=lambda item: item[1])
            xy, distance, match, diameter = ranked[0]
            depth = math.sqrt(max(0, distance ** 2 - xy ** 2))
            observed_margin = ranked[1][1] - distance if len(ranked) > 1 else 0.0
            features = (
                math.log1p(xy), math.log1p(depth), math.log1p(distance),
                math.log1p(gap), math.log1p(observed_margin), len(shortlist), len(ranked),
            )
            return State(features, distance, match == correct and growth(current_diameter, diameter) == reference)

        yield Case(f"{patient}:{identifier}", patient, state(shortlist[:1]), state(shortlist),
                   len(shortlist) - 1, answerable)


class Ridge:
    """Regularized score model. Binary outcomes yield a ranking, not a calibrated probability."""

    def fit(self, features, targets):
        matrix = np.asarray(features, dtype=float)
        self.mean = matrix.mean(axis=0)
        self.scale = np.maximum(matrix.std(axis=0), 1e-8)
        design = self.design(matrix)
        penalty = np.eye(design.shape[1]) * 10
        penalty[0, 0] = 0
        self.weights = np.linalg.solve(design.T @ design + penalty, design.T @ targets)
        return self

    def design(self, matrix):
        normalized = (matrix - self.mean) / self.scale
        return np.column_stack((np.ones(len(normalized)), normalized))

    def predict(self, features):
        return self.design(np.asarray(features, dtype=float)) @ self.weights


def learn(cases):
    states = [state for case in cases for state in ([case.first, case.after]
                                                    if case.extra_cost else [case.first])]
    confidence = Ridge().fit([state.features for state in states],
                             np.array([state.supported for state in states], dtype=float))
    choices = [case for case in cases if case.extra_cost]
    benefit = Ridge().fit(
        [case.first.features for case in choices],
        np.array([int(case.after.supported) - int(case.first.supported) for case in choices]),
    )
    return confidence, benefit


def evidence_state(case):
    if case.first.supported:
        return "first_supported"
    if case.after.supported:
        return "recoverable"
    return "unresolved" if case.answerable else "unavailable"


def learn_recoverability(cases):
    states = [evidence_state(case) for case in cases]
    labels = np.array([[state == label for label in EVIDENCE_STATES] for state in states], dtype=float)
    return Ridge().fit([case.first.features for case in cases], labels)


def recoverability_cutoff(cases, model):
    scores = model.predict([case.first.features for case in cases])
    values = scores[:, 1] - scores[:, 2]
    recovery = np.array([evidence_state(case) == "recoverable" for case in cases])
    unavailable = np.array([evidence_state(case) == "unavailable" for case in cases])
    if not (recovery.any() and unavailable.any()):
        raise ValueError("Calibration requires recoverable and unavailable examples")
    thresholds = np.unique(values[recovery | unavailable])
    return float(max(thresholds, key=lambda cutoff: (
        (values[recovery] >= cutoff).mean() + (values[unavailable] < cutoff).mean(), cutoff,
    )))


def recoverability_metrics(cases, model, cohort, cutoff):
    scores = model.predict([case.first.features for case in cases])
    truth = np.array([EVIDENCE_STATES.index(evidence_state(case)) for case in cases])
    predicted = scores.argmax(axis=1)
    matrix = [{"cohort": cohort, "reference": label, **{
        f"predicted_{prediction}": int(((truth == row) & (predicted == column)).sum())
        for column, prediction in enumerate(EVIDENCE_STATES)
    }} for row, label in enumerate(EVIDENCE_STATES)]
    recovery_scores = scores[:, 1] - scores[:, 2]
    by_policy = {"learned_recoverability": recovery_scores,
                 "lower_residual": np.array([-case.first.residual for case in cases])}
    binary = []
    for policy, values in by_policy.items():
        recovery = values[truth == 1]
        unavailable = values[truth == 2]
        differences = recovery[:, None] - unavailable[None, :]
        binary.append({
            "cohort": cohort, "policy": policy, "recoverable": len(recovery),
            "unavailable": len(unavailable),
            "auroc": float(((differences > 0) + 0.5 * (differences == 0)).mean())
            if differences.size else None,
            "validation_cutoff": cutoff if policy == "learned_recoverability" else None,
            "recoverable_recall": float((recovery >= cutoff).mean())
            if policy == "learned_recoverability" and recovery.size else None,
            "unavailable_recall": float((unavailable < cutoff).mean())
            if policy == "learned_recoverability" and unavailable.size else None,
        })
    return matrix, binary


def rank_policy(cases, policy, budget, confidence, benefit, recoverability=None):
    features = [case.first.features for case in cases]
    first_confidence = confidence.predict(features)
    if policy in {"recoverability_gated", "recoverability_only", "recoverability_unscaled"}:
        class_scores = recoverability.predict(features)
        priorities = class_scores[:, 1].copy()
        if policy != "recoverability_only":
            priorities -= class_scores[:, 2]
        allocation = [i for i, case in enumerate(cases) if case.extra_cost and priorities[i] > 0]
        allocation.sort(key=lambda i: (
            -priorities[i] / (1 if policy == "recoverability_unscaled" else cases[i].extra_cost),
            digest(cases[i].identifier),
        ))
    elif policy == "learned_gain":
        priorities = benefit.predict(features)
        allocation = [i for i in range(len(cases)) if cases[i].extra_cost and priorities[i] > 0]
        allocation.sort(key=lambda i: (-priorities[i] / cases[i].extra_cost, digest(cases[i].identifier)))
    elif policy in {"residual_uncertainty", "learned_uncertainty"}:
        priorities = (np.array([case.first.residual for case in cases])
                      if policy == "residual_uncertainty" else -first_confidence)
        allocation = sorted(range(len(cases)), key=lambda i: (-priorities[i], digest(cases[i].identifier)))
    elif policy in {"nonadaptive_budget", "nonadaptive_learned"}:
        allocation = sorted(range(len(cases)), key=lambda i: digest(cases[i].identifier))
    else:
        allocation = range(len(cases)) if policy == "fixed_top3" else ()

    # Budget is in candidate packets. Candidate 1 is always inspected.
    remaining = max(0, math.floor(budget * len(cases)) - len(cases))
    acquired = set()
    for i in allocation:
        cost = cases[i].extra_cost
        if cost and cost <= remaining:
            remaining -= cost
            acquired.add(i)
    selected = [case.after if i in acquired else case.first for i, case in enumerate(cases)]
    if policy in {"learned_gain", "learned_uncertainty", "learned_first", "nonadaptive_learned",
                  "recoverability_gated", "recoverability_only", "recoverability_unscaled"}:
        scores = confidence.predict([state.features for state in selected])
    else:
        scores = [-state.residual for state in selected]
    candidate_cost = len(cases) + sum(cases[i].extra_cost for i in acquired)
    ranking = sorted(range(len(cases)), key=lambda i: (-scores[i], digest(cases[i].identifier)))
    return selected, ranking, candidate_cost, scores


def measurements(cases, policy, budget, coverage, ranked, *, threshold=None):
    states, ranking, cost, scores = ranked
    if threshold is None:
        count = max(1, round(coverage * len(cases)))
        issued = set(ranking[:count])
    else:
        issued = {i for i, score in enumerate(scores) if score >= threshold}
    unsupported = sum(not states[i].supported for i in issued)
    unavailable = [i for i, case in enumerate(cases) if not case.answerable]
    return {
        "policy": policy, "max_packets_per_case": budget, "target_coverage": coverage,
        "pairs": len(cases), "issued": len(issued), "coverage": len(issued) / len(cases),
        "unsupported": unsupported,
        "unsupported_per_100_issued": 100 * unsupported / len(issued) if issued else None,
        "grounded_per_100_cases": 100 * (len(issued) - unsupported) / len(cases),
        "mean_packets": cost / len(cases), "unanswerable_pairs": len(unavailable),
        "unanswerable_deferred": sum(i not in issued for i in unavailable),
        "recoverable_pairs": sum(evidence_state(case) == "recoverable" for case in cases),
        "recoverable_resolved": sum(evidence_state(cases[i]) == "recoverable" and states[i].supported
                                    for i in issued),
    }


def paired_difference(cases, treatment, baseline, coverage=0.9):
    """Bootstrap the difference in unsupported verdicts per 100 issued by patient."""
    blocks = {case.patient: np.zeros(4, dtype=int) for case in cases}
    count = max(1, round(coverage * len(cases)))
    for column, (states, ranking, _, _) in enumerate((treatment, baseline)):
        for i in ranking[:count]:
            block = blocks[cases[i].patient]
            block[2 * column] += int(not states[i].supported)
            block[2 * column + 1] += 1
    matrix = np.stack(list(blocks.values()))
    draws = np.random.default_rng(42).integers(len(matrix), size=(2000, len(matrix)))
    totals = matrix[draws].sum(axis=1)
    totals = totals[(totals[:, 1] > 0) & (totals[:, 3] > 0)]
    changes = 100 * (totals[:, 0] / totals[:, 1] - totals[:, 2] / totals[:, 3])
    lo, hi = np.quantile(changes, [0.025, 0.975])
    return {
        "target_coverage": coverage, "max_packets_per_case": 1.25,
        "difference_per_100_issued": 100 * (matrix[:, 0].sum() - matrix[:, 2].sum()) / count,
        "interval_low": lo, "interval_high": hi, "observed_patient_clusters": len(blocks),
    }


def experiment(data, out, *, ablations=False):
    raw = {split: list(ct_cases(data, split, lung_only=False))
           for split in ("train", "validation", "test")}
    patients = {split: {row[1] for row in cases} for split, cases in raw.items()}
    for i, first in enumerate(patients):
        for second in list(patients)[i + 1:]:
            if patients[first] & patients[second]:
                raise ValueError(f"Patient overlap between {first} and {second}")
    train = list(make_cases(raw["train"]))
    validation = list(make_cases(raw["validation"]))
    confidence, benefit = learn(train)
    masked_train = list(make_cases(raw["train"], mask_prior=True))
    augmented = train + [case for case in masked_train if not case.answerable]
    augmented_confidence, augmented_benefit = learn(augmented)
    challenge_train = list(make_cases(raw["train"], mixed_challenge=True))
    development = train + [case for natural, case in zip(train, challenge_train) if natural != case]
    challenge_confidence, challenge_benefit = learn(development)
    recoverability = learn_recoverability(development)
    cutoff = recoverability_cutoff(list(make_cases(raw["validation"], mixed_challenge=True)),
                                   recoverability)
    policies = ("fixed_first", "fixed_top3", "nonadaptive_budget", "nonadaptive_learned",
                "residual_uncertainty", "learned_first", "learned_uncertainty", "learned_gain")
    conditions = {
        "natural_all_ct": list(make_cases(raw["test"])),
        "natural_lung_ct": list(make_cases(ct_cases(data, "test"))),
        "masked_bookmark_ct": list(make_cases(raw["test"], mask_prior=True)),
        "mixed_challenge_ct": list(make_cases(raw["test"], mixed_challenge=True)),
        "third_candidate_challenge_ct": list(make_cases(raw["test"], mixed_challenge=True,
                                                       distractor_index=2)),
    }
    rows = []
    locked = []
    comparisons = []
    full_comparisons = []
    options = [(policy, "natural", confidence, benefit) for policy in policies]
    options += [(policy, "augmented", augmented_confidence, augmented_benefit)
                for policy in ("learned_first", "nonadaptive_learned", "learned_uncertainty", "learned_gain")]
    options += [(policy, "mixed", challenge_confidence, challenge_benefit)
                for policy in ("learned_first", "learned_uncertainty", "learned_gain", "recoverability_gated")]
    if ablations:
        options += [(policy, "mixed", challenge_confidence, challenge_benefit)
                    for policy in ("recoverability_only", "recoverability_unscaled")]
    for budget in BUDGETS:
        for policy, fit_data, score_model, gain_model in options:
            calibration = rank_policy(validation, policy, budget, score_model, gain_model, recoverability)
            for name, cases in conditions.items():
                ranked = rank_policy(cases, policy, budget, score_model, gain_model, recoverability)
                for coverage in COVERAGES:
                    rows.append({"cohort": name, "fit_data": fit_data,
                                 **measurements(cases, policy, budget, coverage, ranked)})
                    count = max(1, round(coverage * len(validation)))
                    cutoff = calibration[3][calibration[1][count - 1]]
                    locked.append({"cohort": name, "fit_data": fit_data, "score_cutoff": cutoff,
                                   **measurements(cases, policy, budget, coverage, ranked, threshold=cutoff)})
    for name, cases in conditions.items():
        baseline = rank_policy(cases, "residual_uncertainty", 1.25, confidence, benefit)
        for fit_data, score_model, gain_model in (
            ("natural", confidence, benefit),
            ("augmented", augmented_confidence, augmented_benefit),
        ):
            treatment = rank_policy(cases, "learned_gain", 1.25, score_model, gain_model)
            comparisons.append({
                "cohort": name, "fit_data": fit_data,
                "treatment": "learned_gain", "baseline": "residual_uncertainty",
                **paired_difference(cases, treatment, baseline),
            })
        treatment = rank_policy(cases, "recoverability_gated", 1.25, challenge_confidence,
                                challenge_benefit, recoverability)
        if ablations:
            for policy, fit_data, score_model, gain_model in options:
                if policy == "recoverability_gated":
                    continue
                comparator = rank_policy(cases, policy, 1.25, score_model, gain_model, recoverability)
                full_comparisons.append({
                    "cohort": name, "baseline_fit": fit_data, "baseline": policy,
                    "treatment": "recoverability_gated",
                    "treatment_packets": treatment[2], "baseline_packets": comparator[2],
                    **paired_difference(cases, treatment, comparator),
                })
        baselines = ("residual_uncertainty", "learned_gain")
        if ablations:
            baselines += ("recoverability_only", "recoverability_unscaled")
        for baseline_name in baselines:
            comparator = rank_policy(cases, baseline_name, 1.25, challenge_confidence, challenge_benefit,
                                     recoverability)
            comparisons.append({
                "cohort": name, "fit_data": "mixed", "treatment": "recoverability_gated",
                "baseline": baseline_name, **paired_difference(cases, treatment, comparator),
            })
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "matched_coverage.csv", rows)
    write_csv(out / "locked_threshold.csv", locked)
    write_csv(out / "paired_comparisons.csv", comparisons)
    if ablations:
        write_csv(out / "all_baseline_paired_comparisons.csv", full_comparisons)
    confusion, classification = [], []
    for name, cases in conditions.items():
        matrix, binary = recoverability_metrics(cases, recoverability, name, cutoff)
        confusion.extend(matrix)
        classification.extend(binary)
    write_csv(out / "recoverability_confusion.csv", confusion)
    write_csv(out / "recoverability_auc.csv", classification)
    print("Patient-disjoint source splits:", {name: (len(cases), len(patients[name]))
                                              for name, cases in raw.items()})
    print("Holdout cohorts:", {name: len(cases) for name, cases in conditions.items()})
    print("Additional masked training pairs:", len(augmented) - len(train))
    print(f"Wrote {len(rows)} operating points to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, default=DATA.parent / "results" / "selective")
    parser.add_argument("--ablations", action="store_true")
    args = parser.parse_args()
    experiment(args.data, args.out, ablations=args.ablations)


if __name__ == "__main__":
    main()
