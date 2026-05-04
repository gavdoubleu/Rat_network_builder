"""
Edge builder registry for MetapopulationGraphBuilder.

Register new edge-building strategies with @register_edge_builder('name').
Each builder receives (lats, lons, node_indices, **kwargs) and returns a list
of (u, v, weight) tuples representing *undirected* edges (both directions
must be included by the builder, or the caller symmetrises).

Built-in builders
-----------------
radius_ball : connect all pairs within max_dist_km; w = exp(-d / lambda_km)
delaunay    : Delaunay triangulation pruned by max_dist_km; same weight formula
"""

from __future__ import annotations

from functools import wraps
from typing import Callable

import numpy as np
from scipy.spatial import Delaunay, cKDTree


_EARTH_R_KM = 6371.0

# Registry
edge_builders: dict[str, Callable] = {}


def register_edge_builder(name: str) -> Callable:
    """Decorator to register an edge building function under *name*.

    Example
    -------
    >>> @register_edge_builder('my_method')
    ... def _my(lats, lons, node_indices, **kwargs):
    ...     return []
    >>> edges = build_edges(lats, lons, idx, method='my_method')
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        edge_builders[name] = wrapper
        return wrapper
    return decorator


def build_edges(
    lats: np.ndarray,
    lons: np.ndarray,
    node_indices: np.ndarray,
    method: str = 'radius_ball',
    **kwargs,
) -> list[tuple[int, int, float]]:
    """Dispatch to a registered edge builder.

    Parameters
    ----------
    lats, lons : np.ndarray — positions of all nodes (global index space)
    node_indices : np.ndarray — subset of nodes to connect
    method : str
    **kwargs : forwarded to the builder (e.g. max_dist_km, lambda_km)

    Returns
    -------
    list of (u, v, weight) tuples; both (u,v) and (v,u) are included.
    """
    if method not in edge_builders:
        raise KeyError(f"Unknown edge builder: '{method}'. Registered: {list(edge_builders)}")
    return edge_builders[method](lats, lons, node_indices, **kwargs)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _haversine_km(lat1, lon1, lat2, lon2):
    """Vectorised haversine distance in km."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return 2 * _EARTH_R_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _weight(d_km: float, lambda_km: float) -> float:
    return float(np.exp(-d_km / lambda_km))


# ---------------------------------------------------------------------------
# radius_ball
# ---------------------------------------------------------------------------

@register_edge_builder('radius_ball')
def _radius_ball(
    lats: np.ndarray,
    lons: np.ndarray,
    node_indices: np.ndarray,
    max_dist_km: float,
    lambda_km: float,
    **_,
) -> list[tuple[int, int, float]]:
    """Connect all pairs of nodes within max_dist_km using a radius ball search."""
    if len(node_indices) < 2:
        return []

    sub_lats = lats[node_indices]
    sub_lons = lons[node_indices]
    cos_lat = np.cos(np.radians(sub_lats.mean()))

    # Project to Cartesian for KDTree (same approximation as Delaunay).
    xy = np.column_stack([sub_lons * cos_lat, sub_lats])
    max_deg = max_dist_km / 111.0  # conservative upper bound in degrees

    tree = cKDTree(xy)
    pairs = tree.query_pairs(max_deg)

    edges = []
    for i, j in pairs:
        u, v = int(node_indices[i]), int(node_indices[j])
        d = _haversine_km(sub_lats[i], sub_lons[i], sub_lats[j], sub_lons[j])
        if d > max_dist_km:
            continue
        w = _weight(d, lambda_km)
        edges.append((u, v, w))
        edges.append((v, u, w))

    return edges


# ---------------------------------------------------------------------------
# delaunay
# ---------------------------------------------------------------------------

@register_edge_builder('delaunay')
def _delaunay(
    lats: np.ndarray,
    lons: np.ndarray,
    node_indices: np.ndarray,
    max_dist_km: float,
    lambda_km: float,
    **_,
) -> list[tuple[int, int, float]]:
    """Delaunay triangulation of nodes, pruned by max_dist_km."""
    if len(node_indices) < 3:
        return []

    sub_lats = lats[node_indices]
    sub_lons = lons[node_indices]

    cos_lat = np.cos(np.radians(sub_lats.mean()))
    xy = np.column_stack([sub_lons * cos_lat, sub_lats])

    # Small deterministic jitter to avoid degenerate collinear inputs.
    rng = np.random.default_rng(seed=42)
    xy = xy + rng.uniform(-1e-9, 1e-9, xy.shape)

    tri = Delaunay(xy)

    # Collect unique undirected sub-graph edges.
    edge_set: set[tuple[int, int]] = set()
    for simplex in tri.simplices:
        i, j, k = simplex
        edge_set.add((min(i, j), max(i, j)))
        edge_set.add((min(j, k), max(j, k)))
        edge_set.add((min(i, k), max(i, k)))

    edges = []
    for i, j in edge_set:
        d = _haversine_km(sub_lats[i], sub_lons[i], sub_lats[j], sub_lons[j])
        if d > max_dist_km:
            continue
        u, v = int(node_indices[i]), int(node_indices[j])
        w = _weight(d, lambda_km)
        edges.append((u, v, w))
        edges.append((v, u, w))

    return edges
