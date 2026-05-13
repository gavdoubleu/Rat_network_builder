from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def build_heatmap(eastings: np.ndarray, northings: np.ndarray,
                  utm_extent: dict, bins: int, sigma: float,
                  colourmap: str = 'hot', alpha: float = 0.85) -> np.ndarray:
    """Bin node positions into a 2D density map and Gaussian-smooth it.

    Returns:
        RGBA float32 array of shape (bins, bins, 4).
        Row 0 = southernmost strip (VisPy y-up: row 0 at bottom). No flip needed.
    """
    import matplotlib.pyplot as plt

    e_range = [utm_extent['west'],  utm_extent['east']]
    n_range = [utm_extent['south'], utm_extent['north']]

    # histogram2d: density[i,j] = count in easting-bin i, northing-bin j
    density, _, _ = np.histogram2d(
        eastings, northings, bins=bins, range=[e_range, n_range]
    )
    # Transpose → density[j,i] = (northing_row, easting_col).
    # j=0 is the southernmost row — correct for VisPy y-up.
    density = density.T.astype(np.float32)

    if sigma > 0:
        density = gaussian_filter(density.astype(np.float64), sigma=sigma).astype(np.float32)

    max_val = density.max()
    if max_val > 0:
        density /= max_val

    cmap = plt.get_cmap(colourmap)
    rgba = cmap(density).astype(np.float32)       # (H, W, 4)
    rgba[:, :, 3] = density * alpha               # alpha ∝ density
    return rgba
