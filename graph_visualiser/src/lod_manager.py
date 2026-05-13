from __future__ import annotations


class LodManager:
    """Maps viewport width to LOD level.

    Level 0 — heatmap only          (viewport_width > heatmap_to_nodes_km)
    Level 1 — node circles only     (nodes_to_edges_km < width ≤ heatmap_to_nodes_km)
    Level 2 — node circles + edges  (viewport_width ≤ nodes_to_edges_km)
    """

    def __init__(self, cfg: dict) -> None:
        lod = cfg['lod']
        self._heatmap_threshold_m = lod['heatmap_to_nodes_km'] * 1_000
        self._edge_threshold_m    = lod['nodes_to_edges_km']   * 1_000
        self._level = 0

    @property
    def level(self) -> int:
        return self._level

    def update(self, viewport_width_m: float) -> tuple[int, bool]:
        """Return (level, changed) after updating internal state."""
        if viewport_width_m > self._heatmap_threshold_m:
            new_level = 0
        elif viewport_width_m > self._edge_threshold_m:
            new_level = 1
        else:
            new_level = 2

        changed = new_level != self._level
        self._level = new_level
        return new_level, changed
