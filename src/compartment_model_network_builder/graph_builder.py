"""
MetapopulationGraphBuilder — assembles a flat unified ODE graph.

Usage
-----
builder = MetapopulationGraphBuilder()
builder.add_nodes(load_sgu_nodes(world_data))
builder.add_nodes(load_venue_nodes(world_data, scatter_venues_within_sgu,
                                   scatter_radius_km=2.0))
builder.add_edges(method='delaunay', max_dist_km=15.0, lambda_km=5.0)
builder.add_edges(method='radius_ball', max_dist_km=2.0, lambda_km=0.5)
row_ptr, col_idx, weights = builder.build_csr()
"""

from __future__ import annotations

import numpy as np

from .node_sources import NodeSet
from .edge_builders import build_edges


class MetapopulationGraphBuilder:
    """Accumulates nodes and edges; produces a CSR adjacency graph.

    All nodes are structurally identical — the graph makes no distinction
    between SGU nodes, venue nodes, or future grid nodes.
    """

    def __init__(self):
        self._lats: list[float] = []
        self._lons: list[float] = []
        self._venue_id_lists: list[list[int]] = []
        # Canonical directed edge store: (u, v) -> w (both directions stored).
        # On duplicate, the higher weight wins.
        self._edges: dict[tuple[int, int], float] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_nodes(self, nodeset: NodeSet) -> None:
        """Append all nodes from *nodeset* to the flat node list."""
        self._lats.extend(nodeset.lats.tolist())
        self._lons.extend(nodeset.lons.tolist())
        self._venue_id_lists.extend(nodeset.venue_id_lists)

    def add_edge(self, u: int, v: int, weight: float) -> None:
        """Add a single undirected edge; keep higher weight on collision."""
        if u != v and self._edges.get((u, v), -1.0) < weight:
            self._edges[(u, v)] = weight
            self._edges[(v, u)] = weight

    def add_edges(self, method: str = 'radius_ball', **kwargs) -> None:
        """Build edges over all current nodes using the named edge builder.

        Parameters
        ----------
        method : str — registered edge builder name
        **kwargs — forwarded to the builder (e.g. max_dist_km, lambda_km)
        """
        n = self.n_nodes
        if n == 0:
            return
        lats = np.array(self._lats)
        lons = np.array(self._lons)
        new_edges = build_edges(lats, lons, np.arange(n), method=method, **kwargs)
        for u, v, w in new_edges:
            # Keep the higher weight if this pair already exists.
            if self._edges.get((u, v), -1.0) < w:
                self._edges[(u, v)] = w
                self._edges[(v, u)] = w

    def build_csr(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (row_ptr, col_idx, weights) CSR arrays (int32/float32).

        Raises
        ------
        ValueError if no nodes have been added.
        """
        n = self.n_nodes
        if n == 0:
            raise ValueError("No nodes added. Call add_nodes() first.")

        # Build adjacency lists from edge set.
        adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
        for (u, v), w in self._edges.items():
            adj[u].append((v, w))

        row_ptr = np.zeros(n + 1, dtype=np.int32)
        for u in range(n):
            row_ptr[u + 1] = row_ptr[u] + len(adj[u])

        total = int(row_ptr[n])
        col_idx = np.empty(total, dtype=np.int32)
        weights = np.empty(total, dtype=np.float32)
        for u in range(n):
            start = row_ptr[u]
            for k, (v, w) in enumerate(adj[u]):
                col_idx[start + k] = v
                weights[start + k] = w

        return row_ptr, col_idx, weights

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_nodes(self) -> int:
        return len(self._lats)

    @property
    def lats(self) -> np.ndarray:
        return np.array(self._lats, dtype=np.float64)

    @property
    def lons(self) -> np.ndarray:
        return np.array(self._lons, dtype=np.float64)

    @property
    def venue_id_lists(self) -> list[list[int]]:
        return self._venue_id_lists

    @property
    def venue_id_ptr(self) -> np.ndarray:
        """CSR row pointers into venue_id_data."""
        ptr = np.zeros(self.n_nodes + 1, dtype=np.int32)
        for i, ids in enumerate(self._venue_id_lists):
            ptr[i + 1] = ptr[i] + len(ids)
        return ptr

    @property
    def venue_id_data(self) -> np.ndarray:
        """Flat array of all venue IDs."""
        flat = [vid for ids in self._venue_id_lists for vid in ids]
        return np.array(flat, dtype=np.int32)
