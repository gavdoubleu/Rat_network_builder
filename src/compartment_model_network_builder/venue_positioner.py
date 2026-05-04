"""
Venue position generators for metapopulation graph construction.

Each function takes venue count + SGU location and returns (lats, lons) arrays.
Position generation is decoupled from edge building so alternative strategies
(e.g. real sub-SGU coordinates) can be swapped in without touching other code.
"""

import numpy as np


_EARTH_R_KM = 6371.0


def scatter_venues_within_sgu(
    n_venues: int,
    sgu_lat: float,
    sgu_lon: float,
    scatter_radius_km: float,
    sgu_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly scatter n_venues positions within scatter_radius_km of the SGU centroid.

    Parameters
    ----------
    n_venues : int
    sgu_lat, sgu_lon : float  — SGU centroid in degrees
    scatter_radius_km : float
    sgu_id : int              — used as RNG seed for reproducibility

    Returns
    -------
    lats, lons : np.ndarray, shape (n_venues,)
    """
    if n_venues == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    rng = np.random.default_rng(sgu_id)

    # Sample uniformly in a disk using polar coordinates.
    r_km = scatter_radius_km * np.sqrt(rng.uniform(0.0, 1.0, n_venues))
    theta = rng.uniform(0.0, 2 * np.pi, n_venues)

    # Convert km offsets to lat/lon deltas.
    dlat = np.degrees(r_km * np.cos(theta) / _EARTH_R_KM)
    dlon = np.degrees(r_km * np.sin(theta) / (_EARTH_R_KM * np.cos(np.radians(sgu_lat))))

    return sgu_lat + dlat, sgu_lon + dlon
