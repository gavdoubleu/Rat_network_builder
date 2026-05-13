from __future__ import annotations

import numpy as np


class TooltipManager:
    """Nearest-node query on click → updates a VisPy TextVisual."""

    def __init__(self, graph_data, text_visual, pixel_threshold: float = 20.0) -> None:
        self._graph = graph_data
        self._text  = text_visual
        self._pixel_threshold = pixel_threshold
        self._text.visible = False

    def query(self, utm_x: float, utm_y: float, metres_per_pixel: float) -> None:
        """Find nearest node; show tooltip if within pixel_threshold screen pixels."""
        utm_threshold = self._pixel_threshold * metres_per_pixel
        dist, idx = self._graph.kdtree.query([utm_x, utm_y])

        if dist > utm_threshold:
            self._text.visible = False
            return

        g = self._graph
        node_type_str = 'HLC' if g.node_type[idx] == 0 else 'venue'
        degree = int(g.csr_row_ptr[idx + 1] - g.csr_row_ptr[idx])

        self._text.text = (
            f"Node {idx}  |  {node_type_str}\n"
            f"E: {g.eastings[idx]:.0f} m\n"
            f"N: {g.northings[idx]:.0f} m\n"
            f"Degree: {degree}"
        )
        self._text.pos = np.array([[utm_x, utm_y, 0.2]], dtype=np.float32)
        self._text.visible = True

    def hide(self) -> None:
        self._text.visible = False
