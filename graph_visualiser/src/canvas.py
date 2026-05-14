from __future__ import annotations

import numpy as np
import vispy
import vispy.app
import vispy.scene
from vispy.scene.visuals import Image, Markers, Line, Text
from vispy.visuals.transforms import STTransform

from .lod_manager import LodManager
from .tooltip import TooltipManager


def _hex_to_rgba(hex_colour: str, alpha: float | None = None) -> tuple[float, float, float, float]:
    """Parse a CSS hex colour (#RRGGBB or #RRGGBBAA) into a float RGBA tuple."""
    h = hex_colour.lstrip('#')
    r, g, b = [int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)]
    a = int(h[6:8], 16) / 255.0 if len(h) == 8 else 1.0
    if alpha is not None:
        a = alpha
    return (r, g, b, a)


class GraphCanvas:
    """VisPy-based interactive viewer for the rat network graph."""

    def __init__(self, graph_data, heatmap_rgba: np.ndarray,
                 map_img: np.ndarray, map_utm_extent: dict,
                 style_cfg: dict) -> None:
        self._graph   = graph_data
        self._style   = style_cfg
        self._lod_mgr = LodManager(style_cfg)
        self._utm_ext = map_utm_extent
        self._prev_rect_key: tuple | None = None
        self._ref_mpp: float | None = None

        vispy.use('pyqt5')
        e = map_utm_extent
        utm_w = e['east']  - e['west']
        utm_h = e['north'] - e['south']
        canvas_h = 960
        canvas_w = round(canvas_h * utm_w / utm_h)

        self._canvas = vispy.scene.SceneCanvas(
            title='Rat Network Visualiser',
            keys='interactive',
            bgcolor='#1a1a2a',
            size=(canvas_w, canvas_h),
            show=False,
        )
        self._view = self._canvas.central_widget.add_view()
        # No aspect constraint — the resize handler maintains equal m/px manually
        # via a cover fit, so the map always fills the full canvas without distortion.
        self._view.camera = vispy.scene.PanZoomCamera()

        self._build_terrain(map_img, map_utm_extent)
        self._build_heatmap(heatmap_rgba, map_utm_extent)
        self._build_nodes()
        self._build_edges()
        self._build_tooltip()

        self._view.camera.events.transform_change.connect(self._on_camera_change_event)
        self._canvas.events.draw.connect(self._on_draw_check)
        self._canvas.events.mouse_press.connect(self._on_mouse_press)
        self._canvas.events.resize.connect(self._on_resize)

        self._cover_fit()

    # ------------------------------------------------------------------
    # Visual construction
    # ------------------------------------------------------------------

    def _image_transform(self, img_array: np.ndarray, utm_extent: dict) -> STTransform:
        H, W = img_array.shape[:2]
        scale_x = (utm_extent['east']  - utm_extent['west'])  / W
        scale_y = (utm_extent['north'] - utm_extent['south']) / H
        return STTransform(
            scale=(scale_x, scale_y, 1.0),
            translate=(utm_extent['west'], utm_extent['south'], 0.0),
        )

    def _build_terrain(self, img_array: np.ndarray, utm_extent: dict) -> None:
        self._terrain = Image(img_array, parent=self._view.scene,
                              interpolation='linear')
        self._terrain.transform = self._image_transform(img_array, utm_extent)
        # depth_test=False: ordering controlled by .order, not z-buffer
        self._terrain.set_gl_state(depth_test=False)
        self._terrain.order = 0

    def _build_heatmap(self, rgba_array: np.ndarray, utm_extent: dict) -> None:
        self._heatmap = Image(rgba_array, parent=self._view.scene,
                              interpolation='linear')
        self._heatmap.transform = self._image_transform(rgba_array, utm_extent)
        # 'translucent' enables src_alpha blending so the alpha channel is used
        self._heatmap.set_gl_state('translucent', depth_test=False)
        self._heatmap.order = 1
        self._heatmap.visible = True

    def _build_nodes(self) -> None:
        placeholder = np.zeros((1, 3), dtype=np.float32)
        cfg_hlc   = self._style['nodes']['hlc']
        cfg_venue = self._style['nodes']['venue']

        self._hlc_markers = Markers(parent=self._view.scene)
        self._hlc_markers.set_data(pos=placeholder, symbol='disc',
                                   face_color=_hex_to_rgba(cfg_hlc['colour'],   cfg_hlc['alpha']),
                                   size=cfg_hlc['radius_px'],
                                   edge_width=0)
        self._hlc_markers.set_gl_state(depth_test=False)
        self._hlc_markers.order = 3
        self._hlc_markers.visible = False

        self._venue_markers = Markers(parent=self._view.scene)
        self._venue_markers.set_data(pos=placeholder, symbol='disc',
                                     face_color=_hex_to_rgba(cfg_venue['colour'], cfg_venue['alpha']),
                                     size=cfg_venue['radius_px'],
                                     edge_width=0)
        self._venue_markers.set_gl_state(depth_test=False)
        self._venue_markers.order = 3
        self._venue_markers.visible = False

    def _build_edges(self) -> None:
        cfg = self._style['edges']
        self._edge_line = Line(
            pos=np.zeros((2, 3), dtype=np.float32),
            color=_hex_to_rgba(cfg['colour'], cfg['alpha']),
            width=max(1.0, cfg['width_px']),
            connect='segments',
            parent=self._view.scene,
        )
        self._edge_line.set_gl_state(depth_test=False)
        self._edge_line.order = 2
        self._edge_line.visible = False

    def _build_tooltip(self) -> None:
        cfg = self._style['tooltip']
        self._tooltip_text = Text(
            text='', color=_hex_to_rgba(cfg['text_colour']),
            font_size=cfg['font_size'],
            anchor_x='left', anchor_y='bottom',
            parent=self._view.scene,
        )
        self._tooltip_text.set_gl_state(depth_test=False)
        self._tooltip_text.order = 4
        self._tooltip_mgr = TooltipManager(
            self._graph, self._tooltip_text,
            pixel_threshold=cfg.get('pixel_threshold', 20.0),
        )

    # ------------------------------------------------------------------
    # Camera fit helpers
    # ------------------------------------------------------------------

    def _cover_fit(self) -> None:
        """Fill the canvas with the map using equal x/y scale (cover fit).

        Picks the scale that fills the tighter canvas dimension.  On a
        landscape screen this fills the full width; on portrait, the full
        height.  The centre of the UTM extent is always the view centre.
        """
        e = self._utm_ext
        cw, ch = self._canvas.size
        if cw == 0 or ch == 0:
            return
        utm_w = e['east']  - e['west']
        utm_h = e['north'] - e['south']
        cx = (e['east']  + e['west'])  / 2
        cy = (e['north'] + e['south']) / 2
        scale = min(utm_w / cw, utm_h / ch)  # m/px — fills the tighter dimension
        hw = cw * scale / 2
        hh = ch * scale / 2
        self._view.camera.rect = (cx - hw, cy - hh, cw * scale, ch * scale)
        if self._ref_mpp is None:
            self._ref_mpp = scale

    # ------------------------------------------------------------------
    # Viewport helpers
    # ------------------------------------------------------------------

    def _viewport_bounds(self) -> tuple[float, float, float, float, float]:
        rect = self._view.camera.rect
        return rect.left, rect.right, rect.bottom, rect.top, rect.width

    def _bbox_mask(self, x_min: float, x_max: float,
                   y_min: float, y_max: float) -> np.ndarray:
        g = self._graph
        return ((g.eastings  >= x_min) & (g.eastings  <= x_max) &
                (g.northings >= y_min) & (g.northings <= y_max))

    def _rect_key(self) -> tuple:
        r = self._view.camera.rect
        return (round(r.left, -2), round(r.right, -2),
                round(r.bottom, -2), round(r.top, -2))

    # ------------------------------------------------------------------
    # LOD routines
    # ------------------------------------------------------------------

    def _apply_lod0(self) -> None:
        self._heatmap.visible       = True
        self._hlc_markers.visible   = False
        self._venue_markers.visible = False
        self._edge_line.visible     = False

    def _apply_lod1(self, x_min, x_max, y_min, y_max, metres_per_pixel: float) -> None:
        self._heatmap.visible   = False
        self._edge_line.visible = False
        self._update_node_visuals(self._bbox_mask(x_min, x_max, y_min, y_max), metres_per_pixel)

    def _apply_lod2(self, x_min, x_max, y_min, y_max, metres_per_pixel: float) -> None:
        self._heatmap.visible = False
        mask = self._bbox_mask(x_min, x_max, y_min, y_max)
        self._update_node_visuals(mask, metres_per_pixel)
        self._update_edge_visual(mask)

    def _do_lod_update(self) -> None:
        """Update LOD from current camera state."""
        x_min, x_max, y_min, y_max, width_m = self._viewport_bounds()
        cw, _ = self._canvas.size
        metres_per_pixel = width_m / cw if cw > 0 else 1.0
        level, _ = self._lod_mgr.update(width_m)
        self._tooltip_mgr.hide()
        if level == 0:
            self._apply_lod0()
        elif level == 1:
            self._apply_lod1(x_min, x_max, y_min, y_max, metres_per_pixel)
        else:
            self._apply_lod2(x_min, x_max, y_min, y_max, metres_per_pixel)

    def _zoom_scaled_radius(self, cfg: dict, metres_per_pixel: float) -> float:
        """Scale node radius by zoom level relative to the initial view."""
        base     = cfg['radius_px']
        exponent = self._style['nodes'].get('zoom_exponent', 0.0)
        if exponent == 0.0 or self._ref_mpp is None or metres_per_pixel <= 0:
            return float(base)
        zoom_ratio = self._ref_mpp / metres_per_pixel
        scaled = base * (zoom_ratio ** exponent)
        return float(np.clip(scaled, cfg.get('radius_px_min', 1), cfg.get('radius_px_max', 200)))

    def _update_node_visuals(self, visible_mask: np.ndarray, metres_per_pixel: float) -> None:
        g = self._graph
        cfg_hlc   = self._style['nodes']['hlc']
        cfg_venue = self._style['nodes']['venue']

        def _set_markers(markers, mask, cfg):
            n = int(mask.sum())
            if n == 0:
                markers.visible = False
                return
            pos = np.column_stack([
                g.eastings[mask].astype(np.float32),
                g.northings[mask].astype(np.float32),
                np.zeros(n, dtype=np.float32),
            ])
            radius = self._zoom_scaled_radius(cfg, metres_per_pixel)
            markers.set_data(pos=pos, symbol='disc',
                             face_color=_hex_to_rgba(cfg['colour'], cfg['alpha']),
                             size=radius, edge_width=0)
            markers.visible = True

        _set_markers(self._hlc_markers,   visible_mask & (g.node_type == 0), cfg_hlc)
        _set_markers(self._venue_markers, visible_mask & (g.node_type == 1), cfg_venue)

    def _update_edge_visual(self, visible_mask: np.ndarray) -> None:
        g = self._graph
        visible_indices = np.where(visible_mask)[0]

        if len(visible_indices) > self._style['lod'].get('max_edge_nodes', 5000):
            self._edge_line.visible = False
            return

        degrees = np.diff(g.csr_row_ptr)[visible_indices]
        total   = int(degrees.sum())
        if total == 0:
            self._edge_line.visible = False
            return

        # Vectorised CSR range extraction
        starts          = g.csr_row_ptr[visible_indices]
        repeated_starts = np.repeat(starts, degrees)
        cumsum_d        = np.concatenate([[0], np.cumsum(degrees)[:-1]])
        local_offsets   = np.arange(total, dtype=np.int64) - np.repeat(cumsum_d, degrees)
        csr_indices     = (repeated_starts + local_offsets).astype(np.int64)

        targets      = g.csr_col_idx[csr_indices]
        tgt_visible  = visible_mask[targets]
        src_expanded = np.repeat(visible_indices, degrees)

        valid_sources = src_expanded[tgt_visible]
        valid_targets = targets[tgt_visible]
        if len(valid_sources) == 0:
            self._edge_line.visible = False
            return

        n = len(valid_sources)
        edge_pos = np.zeros((2 * n, 3), dtype=np.float32)
        edge_pos[0::2, 0] = g.eastings[valid_sources]
        edge_pos[0::2, 1] = g.northings[valid_sources]
        edge_pos[1::2, 0] = g.eastings[valid_targets]
        edge_pos[1::2, 1] = g.northings[valid_targets]

        self._edge_line.set_data(pos=edge_pos)
        self._edge_line.visible = True

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------

    def _on_camera_change_event(self, _event) -> None:
        self._prev_rect_key = self._rect_key()
        self._do_lod_update()
        self._canvas.update()

    def _on_resize(self, event) -> None:
        """Re-apply cover fit on window resize so nodes fill the full canvas."""
        cw, ch = event.size
        if cw == 0 or ch == 0:
            return
        rect = self._view.camera.rect
        if rect.width == 0 or rect.height == 0:
            self._cover_fit()
            return
        cx = rect.left + rect.width / 2
        cy = rect.bottom + rect.height / 2
        # Preserve current zoom level (m/px), expand the visible area to fill
        # the new canvas.  min() picks the tighter axis so both fill completely.
        scale = min(rect.width / cw, rect.height / ch)
        hw = cw * scale / 2
        hh = ch * scale / 2
        self._view.camera.rect = (cx - hw, cy - hh, cw * scale, ch * scale)
        self._do_lod_update()
        self._canvas.update()

    def _on_draw_check(self, _event) -> None:
        """Fallback: update LOD on every draw if camera moved."""
        key = self._rect_key()
        if key != self._prev_rect_key:
            self._prev_rect_key = key
            self._do_lod_update()
            # Don't call canvas.update() — already inside a draw event

    def _on_mouse_press(self, event) -> None:
        if event.button != 1:
            return
        x_min, x_max, y_min, y_max, width_m = self._viewport_bounds()
        cw, ch = self._canvas.size
        utm_x = x_min + (event.pos[0] / cw) * (x_max - x_min)
        utm_y = y_min + (1.0 - event.pos[1] / ch) * (y_max - y_min)
        self._tooltip_mgr.query(utm_x, utm_y, metres_per_pixel=width_m / cw)
        self._canvas.update()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> None:
        self._canvas.show()
        vispy.app.run()
