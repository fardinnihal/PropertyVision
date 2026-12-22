"""Measure how bright a photo is with OpenCV."""

import cv2

# Perceived lightness (CIELAB L*, 0-100). These cut-offs are rules of thumb,
# not values learned from labelled data.
DARK_BELOW = 40
BRIGHT_ABOVE = 65


def analyze_brightness(image):
    # OpenCV stores 8-bit L* scaled to 0-255.
    lightness = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[:, :, 0] * (100 / 255)
    mean = float(lightness.mean())
    level = "dark" if mean < DARK_BELOW else "bright" if mean > BRIGHT_ABOVE else "balanced"
    return {
        "level": level,
        "mean_lightness": round(mean, 1),
        "contrast": round(float(lightness.std()), 1),
        "shadow_fraction": round(float((lightness < 10).mean()), 4),
        "highlight_fraction": round(float((lightness > 95).mean()), 4),
    }
