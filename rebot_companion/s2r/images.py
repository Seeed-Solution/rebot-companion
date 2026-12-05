"""RGB image aspect-ratio center-crop, resize, and preprocess spec resolution."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..embedding_publisher import EmbeddingConfigError, _resize_hwc_float32, load_preprocess_config
from ._common import S2RBridgeError, _require_pos_int


def center_crop_resize_rgb(
    img: np.ndarray,
    target_h: int,
    target_w: int,
    *,
    resize_method: str = "bilinear",
) -> np.ndarray:
    """Center-crop to ``target_w / target_h`` aspect ratio, then resize to ``(target_h, target_w, 3)`` uint8."""
    th, tw = _require_pos_int(target_h, "target_h"), _require_pos_int(target_w, "target_w")
    if resize_method not in ("bilinear", "nearest"):
        raise S2RBridgeError(f"resize_method must be 'bilinear' or 'nearest', got {resize_method!r}")
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise S2RBridgeError(
            f"expected uint8 RGB image (H, W, 3), got shape={getattr(img, 'shape', None)} "
            f"dtype={getattr(img, 'dtype', None)}"
        )
    h, w, _ = img.shape
    if h < 1 or w < 1:
        raise S2RBridgeError(f"image dimensions must be >= 1, got {(h, w)}")
    if h == th and w == tw:
        return np.ascontiguousarray(img, dtype=np.uint8)

    target_aspect = tw / float(th)
    if w * th > tw * h:
        crop_w = max(1, min(w, int(round(h * target_aspect))))
        x0 = (w - crop_w) // 2
        cropped = img[:, x0 : x0 + crop_w, :]
    elif w * th < tw * h:
        crop_h = max(1, min(h, int(round(w / target_aspect))))
        y0 = (h - crop_h) // 2
        cropped = img[y0 : y0 + crop_h, :, :]
    else:
        cropped = img

    if cropped.shape[0] == th and cropped.shape[1] == tw:
        return np.ascontiguousarray(cropped, dtype=np.uint8)
    resized = _resize_hwc_float32(np.ascontiguousarray(cropped, dtype=np.float32), th, tw, resize_method)
    return np.ascontiguousarray(np.clip(np.rint(resized), 0.0, 255.0).astype(np.uint8))


def _resolve_image_spec(
    preprocess_path: str | Path | None,
    image_size: tuple[int, int] | None,
) -> tuple[int, int, str, str | None]:
    req_wh: tuple[int, int] | None = None
    if image_size is not None:
        if not isinstance(image_size, (list, tuple)) or len(image_size) != 2:
            raise S2RBridgeError(f"image_size must be a (W, H) tuple of positive integers, got {image_size!r}")
        req_w = _require_pos_int(image_size[0], "image_size.width")
        req_h = _require_pos_int(image_size[1], "image_size.height")
        req_wh = (req_w, req_h)

    if preprocess_path is not None:
        try:
            cfg, sha256 = load_preprocess_config(preprocess_path)
        except (FileNotFoundError, EmbeddingConfigError, ValueError) as exc:
            raise S2RBridgeError(f"invalid preprocess config: {exc}") from exc
        if cfg.color_order != "RGB":
            raise S2RBridgeError(f"preprocess.json color_order must be 'RGB', got {cfg.color_order!r}")
        if req_wh is not None and (req_wh[1], req_wh[0]) != (cfg.height, cfg.width):
            raise S2RBridgeError(
                f"conflicting image size: image_size gives (W={req_wh[0]}, H={req_wh[1]}) "
                f"but preprocess.json specifies (W={cfg.width}, H={cfg.height})"
            )
        return cfg.height, cfg.width, cfg.resize_method, sha256

    return (req_wh[1], req_wh[0], "bilinear", None) if req_wh is not None else (224, 224, "bilinear", None)
