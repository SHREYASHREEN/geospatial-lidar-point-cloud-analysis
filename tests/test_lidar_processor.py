import unittest
import numpy as np
import pandas as pd

from src.lidar_processor import (
    analyze_las, estimate_ground_labels, export_feature_csv,
    export_report_json, validate_coordinates,
)


class LidarProcessorTests(unittest.TestCase):
    def setUp(self):
        self.points = pd.DataFrame({
            "x": [0.0, 1.0, 2.0, 11.0],
            "y": [0.0, 1.0, 2.0, 11.0],
            "z": [10.0, 10.1, 14.0, 20.0],
        })

    def test_coordinate_validation(self):
        x, y, z = validate_coordinates([1, 2], [3, 4], [5, 6])
        self.assertEqual(len(x), 2)
        with self.assertRaises(ValueError):
            validate_coordinates([1], [2, 3], [4])

    def test_estimated_ground_labels(self):
        labels = estimate_ground_labels(self.points, grid_size=10, ground_tolerance=0.2)
        self.assertTrue(bool(labels.iloc[0]))
        self.assertTrue(bool(labels.iloc[1]))
        self.assertFalse(bool(labels.iloc[2]))

    def test_analysis_features_and_counts(self):
        result = analyze_las(self.points, grid_size=10, ground_tolerance=0.2)
        self.assertEqual(result["features"]["point_count"], 4)
        self.assertEqual(result["summary"]["ground_count"] + result["summary"]["non_ground_count"], 4)
        self.assertAlmostEqual(result["features"]["z_min"], 10.0)

    def test_invalid_grid_and_empty_input(self):
        with self.assertRaises(ValueError):
            estimate_ground_labels(self.points, grid_size=0)
        with self.assertRaises(ValueError):
            analyze_las(pd.DataFrame(columns=["x", "y", "z"]))

    def test_exports(self):
        result = analyze_las(self.points)
        self.assertIn(b"class_label", export_feature_csv(result))
        self.assertIn(b"source_file", export_report_json(result, "demo.las"))


if __name__ == "__main__":
    unittest.main()
