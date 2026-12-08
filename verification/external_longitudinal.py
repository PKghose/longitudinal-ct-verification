"""Identify external fixed-current comparisons from published annotation tables."""

import csv
import json
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from external_archive_inventory import ROOT

OUT = Path(__file__).parent / "results" / "external_longitudinal"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def nlst_clinical_tables():
    path = ROOT / "nlst_clinical_780.zip"
    if not path.is_file():
        return {}
    output = {}
    with ZipFile(path) as outer:
        archive_name, = [name for name in outer.namelist() if name.endswith(".zip")]
        with ZipFile(BytesIO(outer.read(archive_name))) as delivery:
            for name in delivery.namelist():
                if "ctab" not in name or not name.endswith(".csv.zip"):
                    continue
                with ZipFile(BytesIO(delivery.read(name))) as archive:
                    csv_name, = [member for member in archive.namelist() if member.endswith(".csv")]
                    with archive.open(csv_name) as source:
                        output[name] = list(csv.DictReader(
                            line.decode("utf-8-sig") for line in source))
    return output


def audit_unlinked_measurements():
    visits = defaultdict(set)
    coverage = {}
    for name in ("cstl_annotations.zip", "cstl_5mm_annotations.zip"):
        path = ROOT / name
        if not path.is_file():
            continue
        with ZipFile(path) as archive:
            member, = [p for p in archive.namelist() if Path(p).name == "annotations.csv"]
            rows = list(csv.DictReader(archive.read(member).decode("utf-8-sig").splitlines()))
        for row in rows:
            patient, _, date = row["seriesuid"].partition("_")
            if date.isdigit() and len(date) == 8:
                visits[patient].add(date)
        coverage[name] = len(rows)
    bstt = read_rows(ROOT / "bstt_annotation.csv") if (ROOT / "bstt_annotation.csv").is_file() else []
    return {
        "cstl": {"annotation_rows_by_archive": coverage,
                 "patients_with_dated_measurements": len(visits),
                 "patients_with_three_measured_dates": sum(len(dates) >= 3 for dates in visits.values()),
                 "public_csv_has_cross_visit_lesion_id": False},
        "bstt": {"annotation_rows": len(bstt),
                 "measured_series": len({row["seriesuid"] for row in bstt}),
                 "public_csv_has_cross_visit_lesion_id": False},
    }


def main():
    source = ROOT / "hcuch" / "final-formatted"
    groups = defaultdict(lambda: defaultdict(list))
    rows = read_rows(source / "recist_measurements.csv")
    for row in rows:
        if row["recist_measurement_mm"]:
            row["mm"] = float(row["recist_measurement_mm"])
            key = row["patient_id"], row["region"], row["lesion_label_alias"]
            if row["mm"] > 0 and all(key):
                groups[key][row["study_date"]].append(row)
    cases = []
    shrinkage_cases = []
    pairs = []
    three_visit_tracks = 0
    ambiguous_visits = 0
    sensitivity = []
    for key, dates in sorted(groups.items()):
        ambiguous_visits += sum(len(records) != 1 for records in dates.values())
        visits = [records[0] for _, records in sorted(dates.items()) if len(records) == 1]
        three_visit_tracks += len(visits) >= 3
        sensitivity.extend((key[0], current["mm"], [p["mm"] for p in visits[:i]])
                           for i, current in enumerate(visits) if i >= 2)
        for i, current in enumerate(visits):
            comparisons = []
            for prior in visits[:i]:
                delta = current["mm"] - prior["mm"]
                growth = delta >= 2 and current["mm"] >= 1.25 * prior["mm"]
                shrinkage = -delta >= 2 and -delta >= .25 * prior["mm"]
                comparisons.append(dict(prior=prior, current=current, growth=growth,
                                        shrinkage=shrinkage, delta_mm=delta))
            pairs.extend(comparisons)
            # Choose the most recent qualifying visit in each class.
            rising = [pair for pair in comparisons if pair["growth"]]
            other = [pair for pair in comparisons if not pair["growth"]]
            if rising and other:
                cases.append(dict(track=key, current=current, growth_prior=rising[-1]["prior"],
                                  no_growth_prior=other[-1]["prior"]))
            smaller = [pair for pair in comparisons if pair["shrinkage"]]
            other = [pair for pair in comparisons if not pair["shrinkage"]]
            if smaller and other:
                shrinkage_cases.append(dict(track=key, current=current,
                                            shrinkage_prior=smaller[-1]["prior"],
                                            no_shrinkage_prior=other[-1]["prior"]))
    eay = read_rows(ROOT / "eay131_v2_metadata.csv")
    eay_tracks = defaultdict(set)
    eay_masks = defaultdict(set)
    for row in eay:
        if row["TrackingUID"] and row["StudyInstanceUID"]:
            key = row["PatientID"], row["TrackingUID"]
            eay_tracks[key].add(row["StudyInstanceUID"])
            if row["SegmentVolume"] and row["Modality"] == "SEG":
                eay_masks[key].add(row["StudyInstanceUID"])
    nlst = read_rows(ROOT / "nlst_16792855_locations.csv")
    nlst_visits = defaultdict(lambda: defaultdict(set))
    for row in nlst:
        if row["series"]:
            nlst_visits[row["PatientID"]][row["Time"]].add(row["series"])
    roster = []
    for patient, visits in sorted(nlst_visits.items()):
        if len(visits) >= 3:
            roster.append({"patient": patient, "series_by_visit": {
                visit: sorted(series) for visit, series in sorted(visits.items())
            }})
    clinical = nlst_clinical_tables()
    clinical_summary = {name: {"rows": len(records), "columns": list(records[0])}
                        for name, records in clinical.items() if records}
    screening_years = defaultdict(set)
    for name, records in clinical.items():
        if "_ctab_" in name:
            for row in records:
                if row["sct_ab_desc"] == "51" and row["sct_long_dia"].replace(".", "", 1).isdigit():
                    screening_years[row["pid"]].add(row["study_yr"])
    for row in roster:
        row["has_measured_abnormality_each_year"] = (
            {"0", "1", "2"} <= screening_years[row["patient"]])
    screening_overlap = sum(row["has_measured_abnormality_each_year"] for row in roster)
    threshold_summary = []
    for endpoint, absolute, relative in (
        ("growth", 2, .25), ("growth", 2, .20), ("growth", 2, .10),
        ("growth", 2, 0), ("shrinkage", 2, .25), ("absolute_change", 2, .25),
    ):
        eligible = []
        for patient, current, priors in sensitivity:
            deltas = [current - prior for prior in priors]
            if endpoint == "shrinkage":
                deltas = [-delta for delta in deltas]
            elif endpoint == "absolute_change":
                deltas = [abs(delta) for delta in deltas]
            labels = {delta >= absolute and delta >= relative * prior
                      for delta, prior in zip(deltas, priors)}
            if len(labels) == 2:
                eligible.append(patient)
        threshold_summary.append(dict(endpoint=endpoint, minimum_mm=absolute,
                                      minimum_fraction=relative, cases=len(eligible),
                                      patients=len(set(eligible))))
    summary = {
        "hcuch": {
            "measurement_rows": len(rows),
            "patients_with_measurements": len({row["patient_id"] for row in rows}),
            "positive_measurement_tracks": len(groups),
            "three_visit_tracks": three_visit_tracks,
            "ambiguous_visits_excluded": ambiguous_visits,
            "ordinary_pairs": len(pairs),
            "growth_pairs": sum(row["growth"] for row in pairs),
            "fixed_current_cases": len(cases),
            "fixed_current_patients": len({case["track"][0] for case in cases}),
            "exploratory_threshold_sensitivity": threshold_summary,
        },
        "eay131": {
            "annotation_rows": len(eay),
            "patients": len({row["PatientID"] for row in eay}),
            "tracks_with_three_studies": sum(len(visits) >= 3 for visits in eay_tracks.values()),
            "volume_annotated_tracks_with_three_studies": sum(len(visits) >= 3 for visits in eay_masks.values()),
        },
        "nlst": {
            "coordinate_rows": len(nlst),
            "patients": len(nlst_visits),
            "patients_with_three_timepoints": sum(len(visits) >= 3 for visits in nlst_visits.values()),
            "includes_reference_diameter": False,
            "public_clinical_tables": clinical_summary,
            "roster_patients_with_a_measured_abnormality_in_each_screening_year": screening_overlap,
        },
        **audit_unlinked_measurements(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("eligibility", summary), ("cases", cases), ("pairs", pairs),
                       ("shrinkage_cases", shrinkage_cases),
                       ("nlst_three_visit_roster", roster)):
        (OUT / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
