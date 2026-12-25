import unittest

import numpy as np

from image_metrics import calculate_metrics


class ImageMetricsTests(unittest.TestCase):
    def test_identical_images_have_perfect_ssim_and_psnr(self):
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        metrics = calculate_metrics(image, image)
        self.assertEqual(metrics["psnr"], float("inf"))
        self.assertAlmostEqual(metrics["ssim"], 1.0)

    def test_images_with_different_dimensions_are_rejected(self):
        reference = np.zeros((16, 16, 3), dtype=np.uint8)
        result = np.zeros((32, 32, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            calculate_metrics(reference, result)


if __name__ == "__main__":
    unittest.main()
