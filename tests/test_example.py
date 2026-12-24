"""Exercise both schedules and the safety veto without a robot or model service."""

import unittest

from examples.preview import preview


class PreviewTest(unittest.TestCase):
    def test_synthetic_rounds(self):
        for number, steps in ((4, 7000), (5, 9000)):
            with self.subTest(round=number):
                data = preview(number)
                self.assertTrue(data["synthetic"])
                self.assertEqual(data["starts"], {"s1_first": 160, "hybrid": 160})
                self.assertEqual(data["steps"], steps)
                self.assertEqual(sum(data["draws"].values()), steps * 32)
                self.assertEqual(data["unique_evolution_windows"], 40_000)
                self.assertEqual(
                    data["covered_by_first_checkpoint"], data["trajectories"]
                )
                self.assertEqual(data["routing"]["clean"]["start"], "s1_only")
                self.assertEqual(data["routing"]["safety_event"]["start"], "hybrid")
