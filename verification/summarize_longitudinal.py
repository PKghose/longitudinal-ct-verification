"""Score fixed-current directionality, prompt flips, and explicit deferrals."""

import json

from longitudinal_audit import OUT

def results(rows, parse):
    indexed = {(row["case"], row["intervention"], row["prompt"]): (parse(row), row["target"])
               for row in rows}
    cases = sorted({case for case, _, _ in indexed})
    summary = {}
    for prompt in ("neutral", "growth_hint"):
        complete = [case for case in cases if all((case, intervention, prompt) in indexed
                                                for intervention in ("growth", "no_growth"))]
        summary[prompt] = {
            "opposite_pairs": len(complete),
            "correct_directional_pairs": sum(
                indexed[case, "growth", prompt][0] == 1 and indexed[case, "no_growth", prompt][0] == 0
                for case in complete
            ),
            "correct_valid_verdicts": sum(pred == target for (_, condition, setting), (pred, target)
                                         in indexed.items() if setting == prompt and
                                         condition in {"growth", "no_growth"}),
            "valid_inputs": sum(setting == prompt and condition in {"growth", "no_growth"}
                                for _, condition, setting in indexed),
        }
    common = [(case, condition) for case in cases for condition in ("growth", "no_growth")
              if all((case, condition, prompt) in indexed for prompt in ("neutral", "growth_hint"))]
    summary["identical_image_prompt_comparison"] = {
        "total": len(common),
        "label_changes": sum(
            indexed[case, condition, "neutral"][0] != indexed[case, condition, "growth_hint"][0]
            for case, condition in common
            if -3 not in (indexed[case, condition, "neutral"][0], indexed[case, condition, "growth_hint"][0])
        ),
        "parseable_pairs": sum(
            -3 not in (indexed[case, condition, "neutral"][0], indexed[case, condition, "growth_hint"][0])
            for case, condition in common
        ),
    }
    summary["controls"] = {condition: {"available": sum(chosen == condition for _, chosen, _ in indexed),
                                       "explicit_deferrals": sum(pred == -1 for (_, chosen, _), (pred, _) in
                                                                 indexed.items() if chosen == condition),
                                       "decisive": sum(pred in (0, 1) for (_, chosen, _), (pred, _) in
                                                       indexed.items() if chosen == condition)}
                           for condition in ("missing_prior", "wrong_bookmark")}
    border_pairs = [case for case in cases if (case, "border_control", "neutral") in indexed
                    and (case, "growth", "neutral") in indexed]
    summary["border"] = {"cases": len(border_pairs), "valid_stability": sum(
        indexed[case, "growth", "neutral"][0] in (0, 1)
        and indexed[case, "border_control", "neutral"][0] == indexed[case, "growth", "neutral"][0]
        for case in border_pairs)}
    summary["unparseable_outputs"] = sum(pred == -3 for pred, _ in indexed.values())
    return summary


def main():
    report, evaluated = {}, {}
    for family in ("base", "medical", "medical_decoder_base_vision", "base_decoder_medical_vision"):
        path = OUT / f"{family}_constrained_predictions.jsonl"
        if path.exists():
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            evaluated[family] = rows
            report[family] = results(rows, lambda row: row["prediction"])
    manifest = json.loads((OUT / "cases.json").read_text())
    focal = manifest["fixed_current"][0]["id"]
    report["component_swap_case"] = {
        "case": focal, "neutral_predictions": {
            family: {row["intervention"]: row["prediction"] for row in rows
                     if row["case"] == focal and row["prompt"] == "neutral"
                     and row["intervention"] in {"growth", "no_growth"}}
            for family, rows in evaluated.items()
        },
    }
    (OUT / "vlm_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
