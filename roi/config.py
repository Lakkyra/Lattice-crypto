"""Configuration schema and strategy resolution for ROI extraction."""

from __future__ import annotations

from dataclasses import dataclass

ORGAN_DEFAULT_STRATEGY: dict[str, str] = {
    "lungs": "two_largest_dark_regions",
    "lung": "two_largest_dark_regions",
    "chest_xray": "two_largest_dark_regions",
    "cxr": "two_largest_dark_regions",
    "brain_ct": "inner_of_bone_ring",
    "head_ct": "inner_of_bone_ring",
    "brain": "largest_outer",
    "brain_mri": "largest_outer",
    "mri_brain": "largest_outer",
    "ellipse": "largest_outer",
    "generic": "largest_outer",
}

VALID_STRATEGIES: set[str] = {
    "two_largest_dark_regions",
    "inner_of_bone_ring",
    "largest_outer",
}

VALID_HULL_MODES: frozenset[str] = frozenset({"none", "per_component", "global"})


@dataclass(frozen=True)
class RoiConfig:
    """Configuration parameters for classical LoG-based ROI extraction.

    Attributes:
        organ: Target organ/modality identifier (e.g. ``"lungs"``, ``"brain"``, ``"brain_ct"``).
        strategy: Optional explicit organ selection strategy name overriding ``organ`` mapping.
        border_px: Outer frame width (in pixels) forced to ``False`` to reserve space for LSB
            steganography metadata. Default is 8.
        margin_px: Safety dilation radius (in pixels) applied to bias toward high recall and avoid
            unencrypted diagnostic tissue leakage. Default is 2.
        denoise_sigma: Gaussian smoothing sigma before LoG filtering (0 disables pre-smoothing).
        log_sigma: Standard deviation for ``scipy.ndimage.gaussian_laplace``.
        zero_crossing_threshold: Explicit absolute strength threshold for Marr-Hildreth
            zero-crossings. When ``None``, uses ``zero_crossing_rel_threshold * max(|LoG|)``.
        zero_crossing_rel_threshold: Relative threshold as a fraction of peak LoG magnitude when
            ``zero_crossing_threshold`` is ``None``.
        hysteresis_low_ratio: Ratio of low-to-high threshold for Marr-Hildreth zero-crossing
            hysteresis propagation (``1.0`` disables hysteresis).
        edge_close_px: Morphological closing radius on binary LoG edges before contour tracking to
            bridge 1-2px breaks.
        contour_backend: Contour tracking backend (``"cv2"`` using ``RETR_TREE`` or ``"skimage"``
            using ``find_contours``).
        morph_close_px: Morphological closing radius during mask clean-up.
        hull: Post-cleanup convex hull mode before safety dilation (``"none"``,
            ``"per_component"``, or ``"global"``). Default is ``"per_component"``.
        min_region_area_frac: Minimum candidate contour area as a fraction of total image pixels.
        max_region_area_frac: Maximum candidate contour area as a fraction of total image pixels.
        keep_components: Number of largest connected components to retain in clean-up. When
            ``None``, defaults to 2 for ``two_largest_dark_regions`` and 1 otherwise.
        clip_percentiles: Optional ``(low, high)`` percentiles for robust normalization to ``[0, 1]``.
        enable_dark_fallback: Enables thoracic bright-wall / LoG-valley fallback when pure
            Marr-Hildreth loops fail to close both lung fields on low-contrast CXRs.
        slice_axis: Axis along which 2D slices are extracted from 3D NIfTI volumes.
        slice_index: Optional slice index for 3D volumes (``None`` uses the middle slice).
    """

    organ: str = "lungs"
    strategy: str | None = None
    border_px: int = 8
    margin_px: int = 2
    denoise_sigma: float = 1.0
    log_sigma: float = 2.5
    zero_crossing_threshold: float | None = None
    zero_crossing_rel_threshold: float = 0.12
    hysteresis_low_ratio: float = 0.45
    edge_close_px: int = 1
    contour_backend: str = "cv2"
    morph_close_px: int = 3
    hull: str = "per_component"
    min_region_area_frac: float = 0.005
    max_region_area_frac: float = 0.75
    keep_components: int | None = None
    clip_percentiles: tuple[float, float] | None = None
    enable_dark_fallback: bool = True
    slice_axis: int = 2
    slice_index: int | None = None

    def __post_init__(self) -> None:
        if self.border_px < 0:
            raise ValueError(f"border_px must be >= 0, got {self.border_px}")
        if self.margin_px < 0:
            raise ValueError(f"margin_px must be >= 0, got {self.margin_px}")
        if self.denoise_sigma < 0:
            raise ValueError(f"denoise_sigma must be >= 0, got {self.denoise_sigma}")
        if self.log_sigma <= 0:
            raise ValueError(f"log_sigma must be > 0, got {self.log_sigma}")
        if self.zero_crossing_rel_threshold < 0:
            raise ValueError("zero_crossing_rel_threshold must be >= 0")
        if not 0.0 <= self.hysteresis_low_ratio <= 1.0:
            raise ValueError("hysteresis_low_ratio must be in [0, 1]")
        if self.edge_close_px < 0 or self.morph_close_px < 0:
            raise ValueError("morphological radii must be >= 0")
        if self.contour_backend not in {"cv2", "skimage"}:
            raise ValueError(
                f"contour_backend must be 'cv2' or 'skimage', got {self.contour_backend!r}"
            )
        if self.hull not in VALID_HULL_MODES:
            raise ValueError(
                f"hull must be one of {sorted(VALID_HULL_MODES)}, got {self.hull!r}"
            )
        if not 0.0 <= self.min_region_area_frac < self.max_region_area_frac <= 1.0:
            raise ValueError("Require 0 <= min_region_area_frac < max_region_area_frac <= 1")
        if self.clip_percentiles is not None:
            lo, hi = self.clip_percentiles
            if not (0.0 <= lo < hi <= 100.0):
                raise ValueError(f"Invalid clip_percentiles: {self.clip_percentiles}")
        self.resolved_strategy()

    def resolved_strategy(self) -> str:
        """Return the validated organ-selection strategy name."""
        if self.strategy is not None:
            if self.strategy not in VALID_STRATEGIES:
                raise ValueError(
                    f"Unknown strategy {self.strategy!r}. Valid options: {sorted(VALID_STRATEGIES)}"
                )
            return self.strategy
        key = self.organ.strip().lower()
        if key not in ORGAN_DEFAULT_STRATEGY:
            raise ValueError(
                f"Unknown organ {self.organ!r}. Known organs: {sorted(ORGAN_DEFAULT_STRATEGY)}"
            )
        return ORGAN_DEFAULT_STRATEGY[key]

    def resolved_keep_components(self) -> int:
        """Return how many connected components to retain during mask clean-up."""
        if self.keep_components is not None:
            return max(1, int(self.keep_components))
        if self.resolved_strategy() == "two_largest_dark_regions":
            return 2
        return 1
