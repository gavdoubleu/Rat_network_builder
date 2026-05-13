#!/usr/bin/env python3
"""Interactive OpenGL visualiser for combined_graph.h5.

Usage:
    python visualise.py
    python visualise.py --graph path/to/combined_graph.h5
    python visualise.py --graph combined_graph.h5 --style style.yaml

Controls:
    Scroll / right-drag   — zoom in/out
    Left-drag             — pan
    Left-click            — inspect nearest node (tooltip)
"""

import argparse
import os
import sys

import yaml

# Ensure src/ package is importable when running from this directory
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from src.data_loader   import load_graph
from src.map_background import load_map_background
from src.heatmap        import build_heatmap
from src.canvas         import GraphCanvas


def _resolve(base_dir: str, path: str) -> str:
    """Resolve path relative to base_dir if not already absolute."""
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(base_dir, path))


def main() -> None:
    parser = argparse.ArgumentParser(description='Rat network graph visualiser')
    parser.add_argument(
        '--graph', default=None,
        help='Path to combined_graph.h5 (default: ../combined_graph.h5)',
    )
    parser.add_argument(
        '--style', default=None,
        help='Path to style YAML (default: style.yaml next to this script)',
    )
    args = parser.parse_args()

    style_path = args.style or os.path.join(_HERE, 'style.yaml')
    with open(style_path) as fh:
        cfg = yaml.safe_load(fh)

    # Resolve relative paths in style config against the style file's directory
    cfg_dir = os.path.dirname(os.path.abspath(style_path))
    cfg['map']['image_path'] = _resolve(cfg_dir, cfg['map']['image_path'])

    graph_path = args.graph or _resolve(_HERE, '../combined_graph.h5')

    utm_zone = cfg['map'].get('utm_zone', 30)

    # --- Load data ---
    graph_data = load_graph(graph_path, utm_zone=utm_zone)

    map_img, utm_extent = load_map_background(
        cfg['map']['image_path'],
        cfg['map']['image_corners_wgs84'],
        utm_zone=utm_zone,
    )

    lod = cfg['lod']
    print("Building heatmap ...")
    heatmap_rgba = build_heatmap(
        graph_data.eastings,
        graph_data.northings,
        utm_extent,
        bins=lod['heatmap_bins'],
        sigma=lod['heatmap_gaussian_sigma'],
        colourmap=lod['heatmap_colourmap'],
        alpha=lod['heatmap_alpha'],
    )

    print("Launching visualiser ...")
    canvas = GraphCanvas(
        graph_data=graph_data,
        heatmap_rgba=heatmap_rgba,
        map_img=map_img,
        map_utm_extent=utm_extent,
        style_cfg=cfg,
    )
    canvas.run()


if __name__ == '__main__':
    main()
