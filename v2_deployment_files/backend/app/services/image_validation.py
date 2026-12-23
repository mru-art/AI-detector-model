"""Server-side upload validation. Authoritative: the browser checks are only for UX."""

from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


class InvalidUpload(ValueError):
    """Carries a user-facing message and an HTTP status."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


@dataclass
class ValidatedImage:
    image: Image.Image
    format: str
    width: int
    height: int
    size_bytes: int


def validate_image(data: bytes, *, max_bytes: int, max_pixels: int, min_side: int) -> ValidatedImage:
    if not data:
        raise InvalidUpload("The file is empty.")
    if len(data) > max_bytes:
        raise InvalidUpload(f"The file is larger than {max_bytes // (1024 * 1024)} MB.", 413)

    Image.MAX_IMAGE_PIXELS = max_pixels  # Pillow raises DecompressionBombError past 2x this
    try:
        # Pass 1: check the real contents (magic bytes), not the filename or Content-Type.
        with Image.open(io.BytesIO(data)) as probe:
            fmt = probe.format
            w, h = probe.size
            if fmt not in ALLOWED_FORMATS:
                raise InvalidUpload("Unsupported format. Use JPEG, PNG or WebP.", 415)
            if w * h > max_pixels:
                raise InvalidUpload(f"The image is too large ({w}x{h}). Maximum is {max_pixels:,} pixels.", 413)
            if min(w, h) < min_side:
                raise InvalidUpload(f"The image is too small. Both sides must be at least {min_side}px.")
            probe.verify()  # detects truncated/corrupt files without decoding everything
        # Pass 2: decode fully (verify() leaves the image unusable).
        img = Image.open(io.BytesIO(data))
        img.load()
    except InvalidUpload:
        raise
    except Image.DecompressionBombError as exc:
        raise InvalidUpload("The image has too many pixels.", 413) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidUpload("That file isn't a valid image.") from exc

    return ValidatedImage(image=img, format=fmt, width=w, height=h, size_bytes=len(data))
