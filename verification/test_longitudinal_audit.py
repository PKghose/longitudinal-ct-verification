import json
import unittest

import numpy as np

from benchmark import growth
from longitudinal_audit import OUT, select
from run_longitudinal_models import interventions


class LongitudinalAuditTests(unittest.TestCase):
    def test_transitive_pair_uses_two_strictly_earlier_priors(self):
        marks = {}
        for visit, mm in enumerate((6, 12, 12), 1):
            mark = (f"1_0{visit}_01/004.png", 10, 10)
            marks[mark] = {"slice": mark[0], "diameter_mm": mm}
        first, second, current = list(marks)
        _, fixed = select(marks, [(first, second), (second, current)], "test", 4)
        self.assertEqual(len(fixed), 1)
        result = fixed[0]
        self.assertEqual(result["growth_prior"]["slice"], first[0])
        self.assertEqual(result["no_growth_prior"]["slice"], second[0])

    @unittest.skipUnless((OUT / "cases.json").exists(), "CT cohort not prepared")
    def test_fixed_current_pixels_and_reference_labels(self):
        manifest = json.loads((OUT / "cases.json").read_text())
        patients = [{case["patient"] for case in manifest[group]}
                    for group in ("train_pairs", "validation_pairs", "test_pairs")]
        self.assertFalse(any(left & right for i, left in enumerate(patients) for right in patients[i+1:]))
        for case in manifest["fixed_current"]:
            by_name = {name: (images, target) for name, images, target in interventions(case)}
            current = by_name["growth"][0][1]
            np.testing.assert_array_equal(current, by_name["no_growth"][0][1])
            np.testing.assert_array_equal(current, by_name["missing_prior"][0][1])
            np.testing.assert_array_equal(current[4:-4, 4:-4],
                                          by_name["border_control"][0][1, 4:-4, 4:-4])
            self.assertTrue(growth(case["current"]["diameter_mm"], case["growth_prior"]["diameter_mm"]))
            self.assertFalse(growth(case["current"]["diameter_mm"], case["no_growth_prior"]["diameter_mm"]))


if __name__ == "__main__":
    unittest.main()
