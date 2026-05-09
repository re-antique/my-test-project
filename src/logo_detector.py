"""Sample brand-logo detector using OpenCV feature matching.

This module compares an input image with a small library of reference logo
images.  It is designed as a practical starting point: collect one or more
approved logo images per brand, then use local visual features (ORB) to score
which brand appears in a target photo.

Example:
    python -m src.logo_detector --image ./sample.jpg --logos ./reference_logos
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class DetectionResult:
    """Detection result for one brand candidate."""

    brand: str
    score: float
    good_matches: int
    reference_image: str


@dataclass(frozen=True)
class LogoReference:
    """Precomputed features for a reference logo image."""

    brand: str
    path: Path
    keypoints: tuple[cv2.KeyPoint, ...]
    descriptors: np.ndarray


class BrandLogoDetector:
    """Detects brand logos by matching ORB features against reference images.

    Directory layout expected by :meth:`from_directory`::

        reference_logos/
          nike/logo_1.png
          apple/logo_1.png
          starbucks/logo_1.png

    Each subdirectory name becomes the brand label.
    """

    def __init__(
        self,
        references: Iterable[LogoReference],
        *,
        min_good_matches: int = 12,
        ratio_test: float = 0.75,
    ) -> None:
        self.references = tuple(references)
        self.min_good_matches = min_good_matches
        self.ratio_test = ratio_test
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        if not self.references:
            raise ValueError("At least one usable reference logo image is required.")

    @classmethod
    def from_directory(
        cls,
        logo_dir: str | Path,
        *,
        max_features: int = 1_500,
        min_good_matches: int = 12,
        ratio_test: float = 0.75,
    ) -> "BrandLogoDetector":
        """Build a detector from a directory of brand reference images."""
        logo_path = Path(logo_dir)
        if not logo_path.exists():
            raise FileNotFoundError(f"Logo directory does not exist: {logo_path}")

        orb = cv2.ORB_create(nfeatures=max_features)
        references: list[LogoReference] = []

        for image_path in sorted(_iter_image_files(logo_path)):
            brand = image_path.parent.name
            image = _read_grayscale(image_path)
            keypoints, descriptors = orb.detectAndCompute(image, None)

            if descriptors is None or len(keypoints) < 2:
                # Small or flat logo files may not produce enough features.
                # Skip them so one weak asset does not break the sample app.
                continue

            references.append(
                LogoReference(
                    brand=brand,
                    path=image_path,
                    keypoints=tuple(keypoints),
                    descriptors=descriptors,
                )
            )

        return cls(
            references,
            min_good_matches=min_good_matches,
            ratio_test=ratio_test,
        )

    def detect(
        self,
        image_path: str | Path,
        *,
        max_features: int = 1_500,
    ) -> DetectionResult | None:
        """Return the highest-scoring brand candidate for a target image.

        A ``None`` result means no reference exceeded ``min_good_matches``.
        """
        target = _read_grayscale(Path(image_path))
        orb = cv2.ORB_create(nfeatures=max_features)
        target_keypoints, target_descriptors = orb.detectAndCompute(target, None)

        if target_descriptors is None or len(target_keypoints) < 2:
            return None

        best: DetectionResult | None = None
        for reference in self.references:
            good_matches = self._count_good_matches(reference.descriptors, target_descriptors)
            score = good_matches / max(len(reference.keypoints), 1)

            candidate = DetectionResult(
                brand=reference.brand,
                score=round(score, 4),
                good_matches=good_matches,
                reference_image=str(reference.path),
            )
            if best is None or candidate.score > best.score:
                best = candidate

        if best is None or best.good_matches < self.min_good_matches:
            return None
        return best

    def rank(
        self,
        image_path: str | Path,
        *,
        max_features: int = 1_500,
    ) -> list[DetectionResult]:
        """Return all brand candidates sorted by score descending."""
        target = _read_grayscale(Path(image_path))
        orb = cv2.ORB_create(nfeatures=max_features)
        _, target_descriptors = orb.detectAndCompute(target, None)

        if target_descriptors is None:
            return []

        results: list[DetectionResult] = []
        for reference in self.references:
            good_matches = self._count_good_matches(reference.descriptors, target_descriptors)
            results.append(
                DetectionResult(
                    brand=reference.brand,
                    score=round(good_matches / max(len(reference.keypoints), 1), 4),
                    good_matches=good_matches,
                    reference_image=str(reference.path),
                )
            )
        return sorted(results, key=lambda result: result.score, reverse=True)

    def _count_good_matches(self, reference_descriptors: np.ndarray, target_descriptors: np.ndarray) -> int:
        matches = self.matcher.knnMatch(reference_descriptors, target_descriptors, k=2)
        good_matches = 0
        for nearest in matches:
            if len(nearest) < 2:
                continue
            first, second = nearest
            if first.distance < self.ratio_test * second.distance:
                good_matches += 1
        return good_matches


def _iter_image_files(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path


def _read_grayscale(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect a brand logo in an image using reference-logo matching.")
    parser.add_argument("--image", required=True, help="Target image that may contain a logo.")
    parser.add_argument("--logos", required=True, help="Directory containing brand subdirectories with logo images.")
    parser.add_argument("--min-good-matches", type=int, default=12, help="Minimum match count required to accept a brand.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of ranked candidates to print.",
    )
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    detector = BrandLogoDetector.from_directory(
        args.logos,
        min_good_matches=args.min_good_matches,
    )
    best = detector.detect(args.image)
    ranked = detector.rank(args.image)[: args.top_k]

    payload = {
        "detected": asdict(best) if best else None,
        "candidates": [asdict(result) for result in ranked],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
