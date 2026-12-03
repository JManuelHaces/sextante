"""Image helpers shared by the dataset preparation scripts.

Working copies are lossless PNGs downsampled so the long side is ``size`` px (default
1024, above every model's input: 896 for MedGemma, 336 for LLaVA-Med) by area averaging,
which never leaves the source's value range. 16-bit sources stay 16-bit; nothing is
inverted or windowed. Every
working copy records where it came from (file name, MD5 of the original, original size
and bit depth, the transform) so it can be traced to, and regenerated from, its source.

:func:`load_for_model` is the single, documented place where a stored image becomes the
8-bit RGB image a processor expects.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

TRANSFORM = "resize_long_side={size} box (area average) float32; PNG lossless"


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _as_array(im: Image.Image) -> tuple[np.ndarray, int]:
    """Pixel array and bit depth (8 or 16) without changing values."""
    if im.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(im, dtype=np.int64)
        if arr.min() < 0 or arr.max() > 65535:
            raise ValueError(f"Unexpected pixel range [{arr.min()}, {arr.max()}]")
        return arr.astype(np.uint16), 16
    if im.mode == "L":
        return np.asarray(im, dtype=np.uint8), 8
    if im.mode in ("RGB", "RGBA", "P", "LA"):
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if (rgb[..., 0] == rgb[..., 1]).all() and (rgb[..., 1] == rgb[..., 2]).all():
            return rgb[..., 0], 8  # grey stored as RGB
        raise ValueError("Colour image: not a radiograph?")
    raise ValueError(f"Unsupported image mode {im.mode}")


def describe(data: bytes) -> dict[str, Any]:
    """Provenance of an original image (file bytes untouched)."""
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        arr, bits = _as_array(im)
    h, w = arr.shape
    return {
        "source_md5": md5_bytes(data),
        "source_size": [w, h],
        "source_bits": bits,
        "source_min": int(arr.min()),
        "source_max": int(arr.max()),
    }


def _first(value: Any) -> Any:
    """DICOM multi-values -> first value; numbers as float, the rest as str."""
    if value is None:
        return None
    if hasattr(value, "__len__") and not isinstance(value, (str, bytes)):
        value = value[0] if len(value) else None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None if value is None else str(value)


def describe_dicom(data: bytes) -> dict[str, Any]:
    """Provenance of an original DICOM (file bytes untouched): size, bit depth, stored
    value range, photometric interpretation (MONOCHROME1 = inverted), rescale/window
    tags and acquisition details useful as artifact variables."""
    import pydicom

    ds = pydicom.dcmread(io.BytesIO(data))
    arr = ds.pixel_array
    return {
        "source_md5": md5_bytes(data),
        "source_size": [int(ds.Columns), int(ds.Rows)],
        "source_bits": int(ds.BitsStored),
        "source_min": int(arr.min()),
        "source_max": int(arr.max()),
        "photometric": str(ds.get("PhotometricInterpretation", "")),
        "rescale_slope": _first(ds.get("RescaleSlope")),
        "rescale_intercept": _first(ds.get("RescaleIntercept")),
        "window_center": _first(ds.get("WindowCenter")),
        "window_width": _first(ds.get("WindowWidth")),
        "modality": str(ds.get("Modality", "")),
        "view_position": str(ds.get("ViewPosition", "")),
        "body_part": str(ds.get("BodyPartExamined", "")),
        "manufacturer": str(ds.get("Manufacturer", "")),
        "series_description": str(ds.get("SeriesDescription", "")),
        "pixel_spacing": _first(ds.get("PixelSpacing") or ds.get("ImagerPixelSpacing")),
    }


def make_working_copy(data: bytes, dst: Path, *, size: int = 1024) -> dict[str, Any]:
    """Write the working copy of an image given as encoded bytes; return provenance."""
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        arr, bits = _as_array(im)
    h, w = arr.shape
    scale = size / max(h, w)
    if scale < 1:
        new = (round(w * scale), round(h * scale))
        resized = Image.fromarray(arr.astype(np.float32)).resize(new, Image.Resampling.BOX)
        out = np.asarray(resized)
        top = 65535 if bits == 16 else 255
        out = np.clip(np.rint(out), 0, top).astype(np.uint16 if bits == 16 else np.uint8)
    else:
        out = arr  # already small: copy pixels unchanged
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save(dst, format="PNG", optimize=False, compress_level=6)
    return {
        "source_md5": md5_bytes(data),
        "source_size": [w, h],
        "source_bits": bits,
        "source_min": int(arr.min()),
        "source_max": int(arr.max()),
        "stored_size": [int(out.shape[1]), int(out.shape[0])],
        "transform": TRANSFORM.format(size=size) if scale < 1 else "copy; PNG lossless",
    }


def load_for_model(
    path: str | Path,
    *,
    window: tuple[float, float] | None = None,
    invert: bool = False,
) -> Image.Image:
    """Stored image -> 8-bit RGB for a VLM processor.

    DICOM (``.dcm``) and 16-bit images are scaled linearly from ``window = (low, high)``
    to [0, 255] (a processor's own ``convert("RGB")`` would clip them to white). Pass the source's
    ``(source_min, source_max)`` from the provenance so an original and its working copy
    are mapped identically; without it the image's own min and max are used.
    ``invert`` flips MONOCHROME1 images so bone is bright. 8-bit images are passed
    through unchanged.
    """
    if str(path).lower().endswith(".dcm"):
        import pydicom

        arr, bits = pydicom.dcmread(path).pixel_array, 16
    else:
        with Image.open(path) as im:
            im.load()
            arr, bits = _as_array(im)
    if bits == 16:
        a = arr.astype(np.float32)
        lo, hi = window if window is not None else (float(a.min()), float(a.max()))
        arr = (
            np.zeros_like(a, dtype=np.uint8)
            if hi <= lo
            else np.rint(np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        )
    if invert:
        arr = 255 - arr
    return Image.fromarray(arr).convert("RGB")
