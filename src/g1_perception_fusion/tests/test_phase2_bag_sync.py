"""Timestamp statistics tests that run without ROS."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from phase2_bag_sync import matching_stats, nearest


class MatchingStatsTests(unittest.TestCase):
    def test_exact_boundary_and_tie_reuse(self):
        stats = matching_stats([100, 200], [150, 250], 50)
        # Ties select the earlier source, so both references use timestamp 150.
        self.assertEqual(stats['coverage_percent'], 100)
        self.assertEqual(stats['reuse_percent'], 50)
        self.assertEqual(nearest([150, 250], 200), 150)

    def test_missing_frames_count_in_coverage(self):
        stats = matching_stats([100, 200, 300, 400], [100, 200], 0)
        self.assertEqual(stats['coverage_percent'], 50)
        self.assertEqual(stats['reuse_percent'], 0)

    def test_no_matches_has_undefined_reuse(self):
        stats = matching_stats([100], [200], 99)
        self.assertEqual(stats['coverage_percent'], 0)
        self.assertIsNone(stats['reuse_percent'])

    def test_duplicates_are_not_independent_frames(self):
        stats = matching_stats([100, 100, 101], [100, 100], 1)
        self.assertEqual(stats['source_duplicate_timestamps'], 1)
        self.assertEqual(stats['unique_accepted_source_timestamps'], 1)
        self.assertEqual(stats['reused_matches'], 2)

    def test_invalid_input(self):
        for reference, source, tolerance in [([], [1], 0), ([1], [], 0), ([1], [1], -1)]:
            with self.assertRaises(ValueError):
                matching_stats(reference, source, tolerance)


if __name__ == '__main__':
    unittest.main()
