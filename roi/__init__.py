"""ROI extraction package for Selective Medical Image Cryptography."""

from .config import ORGAN_DEFAULT_STRATEGY, VALID_HULL_MODES, VALID_STRATEGIES, RoiConfig
from .pipeline import (
    ExtractionResult,
    compress_mask_zlib,
    extract_roi_details,
    polygons_to_mask,
    roi_mask,
    roi_mask_with_polygons,
    roi_masks,
    serialize_polygons,
)
from .policies import (
    PolicyOutput,
    VALID_BORDER_POLICIES,
    VALID_HULL_POLICIES,
    VALID_MODALITIES,
    VALID_ROI_POLICIES,
    extract_body_roi,
    extract_ct_lungs_roi,
)
from .strategies import STRATEGIES, get_strategy, register_strategy

__all__ = [
    "ORGAN_DEFAULT_STRATEGY",
    "STRATEGIES",
    "VALID_BORDER_POLICIES",
    "VALID_HULL_MODES",
    "VALID_HULL_POLICIES",
    "VALID_MODALITIES",
    "VALID_ROI_POLICIES",
    "VALID_STRATEGIES",
    "ExtractionResult",
    "PolicyOutput",
    "RoiConfig",
    "compress_mask_zlib",
    "extract_body_roi",
    "extract_ct_lungs_roi",
    "extract_roi_details",
    "get_strategy",
    "polygons_to_mask",
    "register_strategy",
    "roi_mask",
    "roi_mask_with_polygons",
    "roi_masks",
    "serialize_polygons",
]
