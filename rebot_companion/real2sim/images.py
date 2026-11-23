"""Decode budgets for capture-bundle frame images (header probe before any pixel decode)."""

from __future__ import annotations

from pathlib import Path

# One frame image: 4096 x 4096 RGB is 48 MiB decoded.
MAX_IMAGE_PIXELS = 4096 * 4096
# All frame images decoded by one BEV build or one verification run (unique image files only).
MAX_TOTAL_DECODED_PIXELS = 64 * 1024 * 1024
# Matched-render frames per verification run.
MAX_COMPARE_FRAMES = 32


def probe_image_size(path: Path, label: str, *, max_pixels: int | None = None) -> tuple[int, int]:
    """Return ``(width, height)`` from the image header without decoding pixels; enforce ``max_pixels``."""
    from PIL import Image

    if max_pixels is None:
        max_pixels = MAX_IMAGE_PIXELS

    try:
        with Image.open(path) as im:
            width, height = (int(v) for v in im.size)
    except Image.DecompressionBombError as exc:
        raise ValueError(f"{label}: image {path} exceeds the decoder pixel limit: {exc}") from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise ValueError(f"{label}: cannot decode image header of {path}: {exc}") from exc
    if width <= 0 or height <= 0:
        raise ValueError(f"{label}: image {path} has invalid size {width}x{height}")
    if width * height > max_pixels:
        raise ValueError(
            f"{label}: image {path} is {width}x{height} = {width * height} pixels, above the {max_pixels} pixel limit"
        )
    return width, height


class DecodeBudget:
    """Running total of decoded pixels; ``reserve`` raises before a decode would exceed the budget."""

    def __init__(self, max_total_pixels: int | None = None) -> None:
        self.max_total_pixels = int(MAX_TOTAL_DECODED_PIXELS if max_total_pixels is None else max_total_pixels)
        self.used = 0

    def reserve(self, width: int, height: int, label: str) -> None:
        need = int(width) * int(height)
        if self.used + need > self.max_total_pixels:
            raise ValueError(
                f"{label}: decoding {width}x{height} would bring the decoded total to {self.used + need} pixels, "
                f"above the {self.max_total_pixels} pixel budget (use fewer or smaller frames)"
            )
        self.used += need
