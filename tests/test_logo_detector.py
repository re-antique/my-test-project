from pathlib import Path
import importlib.util
import tempfile
import unittest

HAS_IMAGE_DEPENDENCIES = (
    importlib.util.find_spec("cv2") is not None
    and importlib.util.find_spec("numpy") is not None
)

if HAS_IMAGE_DEPENDENCIES:
    import cv2
    import numpy as np

    from src.logo_detector import BrandLogoDetector
else:
    cv2 = None
    np = None
    BrandLogoDetector = None


class BrandLogoDetectorTest(unittest.TestCase):
    @unittest.skipIf(
        not HAS_IMAGE_DEPENDENCIES,
        "OpenCV and NumPy are not installed in this environment",
    )
    def test_detects_matching_reference_logo(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            brand_dir = root / "sample_brand"
            brand_dir.mkdir()

            logo = np.zeros((220, 220), dtype=np.uint8)
            cv2.rectangle(logo, (30, 30), (190, 190), 255, 4)
            cv2.line(logo, (40, 180), (180, 40), 255, 6)
            cv2.circle(logo, (112, 112), 35, 255, 3)
            cv2.imwrite(str(brand_dir / "logo.png"), logo)

            scene = np.zeros((360, 360), dtype=np.uint8)
            scene[70:290, 70:290] = logo
            scene_path = root / "scene.png"
            cv2.imwrite(str(scene_path), scene)

            detector = BrandLogoDetector.from_directory(root, min_good_matches=4)
            result = detector.detect(scene_path)

            self.assertIsNotNone(result)
            self.assertEqual(result.brand, "sample_brand")
            self.assertGreaterEqual(result.good_matches, 4)


if __name__ == "__main__":
    unittest.main()
