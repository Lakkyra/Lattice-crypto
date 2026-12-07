"""ROI extraction package for Selective Medical Image Cryptography."""

from .config import ORGAN_DEFAULT_STRATEGY, VALID_HULL_MODES, VALID_STRATEGIES, RoiConfig
from .pipeline import (
    ExtractionResult,
    compress_mask_zlib,
    extract_roi_details,
    polygons_to_mask,
    roi_mask,
    roi_mask_with_polygons,
    serialize_polygons,
)
from .strategies import STRATEGIES, get_strategy, register_strategy

__all__ = [
    "ORGAN_DEFAULT_STRATEGY",
    "STRATEGIES",
    "VALID_HULL_MODES",
    "VALID_STRATEGIES",
    "ExtractionResult",
    "RoiConfig",
    "compress_mask_zlib",
    "extract_roi_details",
    "get_strategy",
    "polygons_to_mask",
    "register_strategy",
    "roi_mask",
    "roi_mask_with_polygons",
    "serialize_polygons",
]
