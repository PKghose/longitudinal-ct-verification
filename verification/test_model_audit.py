import unittest

import numpy as np

from model_audit import border, metrics, paired_clean, shuffled


class ModelAuditTests(unittest.TestCase):
    def test_shuffle_preserves_histogram_but_changes_layout(self):
        image = np.arange(64 * 64, dtype=np.int32).reshape(64, 64)
        changed = shuffled(image)
        self.assertFalse(np.array_equal(image, changed))
        np.testing.assert_array_equal(np.sort(changed.ravel()), image.ravel())

    def test_border_edit_preserves_image_interior(self):
        image = np.full((128, 128), 255, dtype=np.uint8)
        edited = border(image)
        np.testing.assert_array_equal(image[4:-4, 4:-4], edited[4:-4, 4:-4])
        self.assertTrue(np.all(edited[:4] == 0))

    def test_missing_and_insufficient_are_counted_separately(self):
        labels = np.array([0, 1, 0])
        rows = [{"index": 0, "condition": "clean", "prediction": 0},
                {"index": 1, "condition": "clean", "prediction": -1}]
        result = metrics(rows, np.arange(3), labels)["clean"]
        self.assertEqual((result["cases"], result["insufficient"], result["accuracy"]), (2, 1, 0.5))

    def test_correct_pair_requires_predictions_in_both_directions(self):
        rows = [{"index": 0, "condition": "clean", "prediction": 0},
                {"index": 1, "condition": "clean", "prediction": 1},
                {"index": 2, "condition": "clean", "prediction": 1},
                {"index": 3, "condition": "clean", "prediction": 0}]
        self.assertEqual(paired_clean(rows, np.array([[0, 1], [2, 3]])),
                         {"pairs": 2, "both_correct": 1, "prediction_changes": 2})


if __name__ == "__main__":
    unittest.main()
