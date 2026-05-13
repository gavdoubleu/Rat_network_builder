from __future__ import annotations

import os

import numpy as np
from PIL import Image

from .coord_utils import wgs84_to_utm


def load_map_background(image_path: str, image_corners_wgs84: dict,
                        utm_zone: int = 30) -> tuple[np.ndarray, dict]:
    """Load terrain PNG and compute its UTM extent.

    Returns:
        img_array: float32 RGBA (H, W, 4), row 0 = south (VisPy y-up convention).
        utm_extent: dict with west/east/south/north in UTM metres.
    """
    Image.MAX_IMAGE_PIXELS = None
    image_path = os.path.abspath(image_path)
    print(f"Loading terrain image: {image_path}")

    img = Image.open(image_path).convert('RGBA')

    c = image_corners_wgs84
    # Convert NW (top-left) and SE (bottom-right) pixel corners independently.
    # Taking min/max of all 4 corners is wrong for UTM: due to meridian convergence
    # the SW corner has a lower easting than the NW corner, and the NE a higher
    # northing than the NW corner — using min/max misplaces the image by ~40 km.
    e_nw, n_nw = wgs84_to_utm(np.array([c['north']]), np.array([c['west']]), zone=utm_zone)
    e_se, n_se = wgs84_to_utm(np.array([c['south']]), np.array([c['east']]), zone=utm_zone)

    utm_extent = {
        'west':  float(e_nw[0]),
        'east':  float(e_se[0]),
        'south': float(n_se[0]),
        'north': float(n_nw[0]),
    }

    # PIL rows are top→bottom (north→south).  Flip so row 0 = south for VisPy (y-up).
    img_array = np.flipud(np.array(img, dtype=np.float32) / 255.0)

    print(f"  UTM extent  E:[{utm_extent['west']:.0f}, {utm_extent['east']:.0f}]"
          f"  N:[{utm_extent['south']:.0f}, {utm_extent['north']:.0f}]")
    return img_array, utm_extent
