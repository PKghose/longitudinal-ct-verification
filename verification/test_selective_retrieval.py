import unittest

from selective_retrieval import Case, State, evidence_state, measurements


class SelectiveRetrievalTests(unittest.TestCase):
    def test_separates_recoverable_unavailable_and_unresolved(self):
        good = State((), 1, True)
        bad = State((), 9, False)
        self.assertEqual(evidence_state(Case("c1", "p1", good, bad, 1, True)), "first_supported")
        self.assertEqual(evidence_state(Case("c2", "p2", bad, good, 1, True)), "recoverable")
        self.assertEqual(evidence_state(Case("c3", "p3", bad, bad, 1, True)), "unresolved")
        self.assertEqual(evidence_state(Case("c4", "p4", bad, bad, 1, False)), "unavailable")

    def test_resolving_recoverable_case_requires_supported_issued_verdict(self):
        good = State((), 1, True)
        bad = State((), 9, False)
        cases = [Case("c1", "p1", bad, good, 1, True), Case("c2", "p2", bad, bad, 1, False)]
        metrics = measurements(cases, "example", 1.5, 0.5, ([good, bad], [0, 1], 3, [0.9, 0.1]))
        self.assertEqual(metrics["issued"], 1)
        self.assertEqual(metrics["recoverable_resolved"], 1)
        self.assertEqual(metrics["unanswerable_deferred"], 1)
        self.assertEqual(metrics["unsupported"], 0)


if __name__ == "__main__":
    unittest.main()
