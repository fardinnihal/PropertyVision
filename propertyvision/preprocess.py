"""Decode and normalise images with OpenCV."""

from pathlib import Path

import cv2
import numpy as np

MAX_SIDE = 1024


def decode_image(data, max_side=MAX_SIDE):
    """Decode image bytes to RGB uint8, honouring EXIF rotation.

    Large photos are shrunk so the longest side is `max_side`. Contrast and
    exposure are left alone because brightness is measured from this image.
    """
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR) if buffer.size else None
    if image is None:
        raise ValueError("The file is not a readable image.")
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def load_image(path, max_side=MAX_SIDE):
    return decode_image(Path(path).read_bytes(), max_side)
