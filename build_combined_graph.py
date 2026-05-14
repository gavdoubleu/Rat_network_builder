#!/usr/bin/env python3
"""
Build a combined HLC grid + venue metapopulation graph.

Nodes
-----
  HLC    : 500m×500m grid cells (DominantType not in blocklist, secondary
           blocked coverage < HLC_RECLAMATION_THRESHOLD) minus any cell
           whose centroid is strictly inside an SGU scatter square.
  venue  : fictitious scatter within each SGU's bounding square
           (side_m = 10*sqrt(n_venues)), half the venues selected per SGU.

Edges
-----
  HLC–HLC     : undirected rook adjacency, weight 1.0
  venue–venue : Delaunay triangulation within each SGU,
                max dist MAX_VENUE_DIST_M (default 100 m), weight 1.0
  venue → HLC : each convex-hull venue connects to the single nearest
                HLC node in its outward cone, within MAX_SCATTER_DIST_M
                (default 500 m), weight 1.0

Output
------
  HDF5 via export_hdf5, plus /nodes/node_type int8 (0=HLC, 1=venue).

Usage
-----
  python build_combined_graph.py [--world WORLD_H5] [--db DB]
                                  [--blocked CSV] [--out H5]
"""

import argparse
import glob
import logging

import h5py
import numpy as np
import pyproj
from scipy.spatial import ConvexHull, Delaunay, cKDTree

from build_hlc_graph import (
    load_blocked_types, load_hlc_cells,
    _apply_secondary_blocklist, HLC_RECLAMATION_THRESHOLD,
    DemSampler, _apply_elevation_filter, MIN_ELEVATION_M,
    DEFAULT_TERRAIN_DIR,
)
from src.compartment_model_network_builder.graph_builder import MetapopulationGraphBuilder
from src.compartment_model_network_builder.hdf5_export import export_hdf5
from src.compartment_model_network_builder.node_sources import NodeSet
from src.compartment_model_network_builder.world_reader import load_world_data

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

WORLD_H5           = "../../MAY2/MAY/world_state_medieval.h5"
OUTPUT_H5          = "combined_graph.h5"
SEED               = 42
MAX_VENUE_DIST_M   = 100.0
MAX_SCATTER_DIST_M = 500.0

DEFAULT_DB_GLOB     = "data/*.geodatabase"
DEFAULT_BLOCKED_CSV = "data/unique_types/blocked_dominant_types.csv"
_DEFAULT_TERRAIN_DIR = DEFAULT_TERRAIN_DIR


# ── Helpers ───────────────────────────────────────────────────────────────────

def _cells_in_scatter_square(
    sgu_easting: float,
    sgu_northing: float,
    half_m: float,
    grid_index: dict[tuple[int, int], int],
) -> list[int]:
    """Indices (into all_cells) whose BNG centroid is strictly inside the square."""
    # Cell centroid easting = grid_col*500 + 250; condition is strict inequality.
    col_lo = int(np.ceil( (sgu_easting  - half_m - 250) / 500 + 1e-9))
    col_hi = int(np.floor((sgu_easting  + half_m - 250) / 500 - 1e-9))
    row_lo = int(np.ceil( (sgu_northing - half_m - 250) / 500 + 1e-9))
    row_hi = int(np.floor((sgu_northing + half_m - 250) / 500 - 1e-9))
    result = []
    for col in range(col_lo, col_hi + 1):
        for row in range(row_lo, row_hi + 1):
            idx = grid_index.get((col, row))
            if idx is not None:
                result.append(idx)
    return result


def _connect_to_nearest_hlc(
    node_start: int,
    ox: np.ndarray,
    oy: np.ndarray,
    sgu_e: float,
    sgu_n: float,
    surviving_bng: np.ndarray,
    hlc_kdtree: cKDTree,
    builder: MetapopulationGraphBuilder,
    max_dist_m: float,
) -> None:
    """Connect every venue to its nearest HLC node (no direction constraint)."""
    venue_bng = np.column_stack([sgu_e + ox, sgu_n + oy])
    dists, idxs = hlc_kdtree.query(venue_bng)
    for i, (d, c) in enumerate(zip(dists, idxs)):
        if d <= max_dist_m:
            builder.add_edge(node_start + i, int(c), 1.0)


def _connect_hull_venues_to_hlc(
    node_start: int,
    ox: np.ndarray,
    oy: np.ndarray,
    sgu_e: float,
    sgu_n: float,
    surviving_bng: np.ndarray,
    hlc_kdtree: cKDTree,
    builder: MetapopulationGraphBuilder,
    max_dist_m: float,
) -> None:
    """Connect each convex-hull venue to the nearest HLC node in its outward cone."""
    try:
        hull = ConvexHull(np.column_stack([ox, oy]))
    except Exception:
        _connect_to_nearest_hlc(
            node_start, ox, oy, sgu_e, sgu_n,
            surviving_bng, hlc_kdtree, builder, max_dist_m,
        )
        return

    # Map hull vertex → incident facet indices
    vertex_to_facets: dict[int, list[int]] = {int(v): [] for v in hull.vertices}
    for facet_idx, simplex in enumerate(hull.simplices):
        for v in simplex:
            vertex_to_facets[int(v)].append(facet_idx)

    for v in hull.vertices:
        v = int(v)
        vbng = np.array([sgu_e + ox[v], sgu_n + oy[v]])
        candidates = hlc_kdtree.query_ball_point(vbng, max_dist_m)

        best_dist = np.inf
        best_hlc  = -1
        for c in candidates:
            # Convert absolute BNG to offset space (same as hull equations)
            dx = surviving_bng[c, 0] - sgu_e
            dy = surviving_bng[c, 1] - sgu_n
            in_outward_cone = all(
                hull.equations[f, 0] * dx + hull.equations[f, 1] * dy + hull.equations[f, 2] > 0
                for f in vertex_to_facets[v]
            )
            if in_outward_cone:
                d = float(np.hypot(vbng[0] - surviving_bng[c, 0],
                                   vbng[1] - surviving_bng[c, 1]))
                if d < best_dist:
                    best_dist = d
                    best_hlc  = c
        if best_hlc >= 0:
            builder.add_edge(node_start + v, best_hlc, 1.0)


# ── Main ──────────────────────────────────────────────────────────────────────

def build(
    world_h5: str,
    db_path: str,
    blocked_csv: str,
    output_h5: str,
    terrain_dir: str = _DEFAULT_TERRAIN_DIR,
    max_venue_dist_m: float = MAX_VENUE_DIST_M,
    max_scatter_dist_m: float = MAX_SCATTER_DIST_M,
    seed: int = SEED,
) -> None:
    rng = np.random.default_rng(seed)

    # ── 1. HLC cells ─────────────────────────────────────────────────────────
    log.info("Loading blocked types from %s ...", blocked_csv)
    blocked_types = load_blocked_types(blocked_csv)
    log.info("Loading HLC cells from %s ...", db_path)
    all_cells = load_hlc_cells(db_path, blocked_types)
    log.info("  %d cells after dominant-type filter", len(all_cells))
    all_cells = _apply_secondary_blocklist(all_cells, blocked_types, HLC_RECLAMATION_THRESHOLD)
    log.info("Indexing DEM tiles from %s ...", terrain_dir)
    dem = DemSampler(terrain_dir)
    all_cells = _apply_elevation_filter(all_cells, dem, MIN_ELEVATION_M)
    log.info("  %d HLC cells (pre-deletion)", len(all_cells))

    grid_index: dict[tuple[int, int], int] = {
        (c['grid_col'], c['grid_row']): i for i, c in enumerate(all_cells)
    }

    # ── 2. World data ─────────────────────────────────────────────────────────
    log.info("Loading world data from %s ...", world_h5)
    world_data = load_world_data(world_h5)
    log.info("  %d SGUs, %d venues", len(world_data.sgus), len(world_data.venues))

    venues_by_sgu: dict[str, list] = {}
    for venue in world_data.venues:
        venues_by_sgu.setdefault(venue.sgu_name, []).append(venue)

    # ── 3. Coordinate transformers ────────────────────────────────────────────
    to_bng = pyproj.Transformer.from_crs('EPSG:4326', 'EPSG:27700', always_xy=True)
    to_wgs = pyproj.Transformer.from_crs('EPSG:27700', 'EPSG:4326', always_xy=True)

    # ── 4. Scatter venues; build deletion set ─────────────────────────────────
    log.info("Scattering venues and computing HLC deletion set ...")
    deletion_set: set[int] = set()
    sgu_scatter_data: list[dict] = []

    for sgu in world_data.sgus:
        all_venues = venues_by_sgu.get(sgu.name, [])
        n_total    = len(all_venues)
        if n_total == 0:
            continue

        sgu_e, sgu_n = to_bng.transform(sgu.longitude, sgu.latitude)
        n_select     = max(1, n_total // 2)
        selected     = [all_venues[i] for i in rng.permutation(n_total)[:n_select]]
        half_m       = 5.0 * np.sqrt(n_total)
        ox           = rng.uniform(-half_m, half_m, n_select)
        oy           = rng.uniform(-half_m, half_m, n_select)

        deletion_set.update(_cells_in_scatter_square(sgu_e, sgu_n, half_m, grid_index))
        sgu_scatter_data.append({
            'sgu_e':    sgu_e,
            'sgu_n':    sgu_n,
            'selected': selected,
            'ox':       ox,
            'oy':       oy,
        })

    log.info("  %d HLC cells deleted (inside SGU scatter squares)", len(deletion_set))

    # ── 5. Rook graph on surviving HLC cells ──────────────────────────────────
    surviving_cells = [c for i, c in enumerate(all_cells) if i not in deletion_set]
    log.info("  %d surviving HLC cells", len(surviving_cells))

    surviving_e = np.array([c['easting']  for c in surviving_cells])
    surviving_n = np.array([c['northing'] for c in surviving_cells])
    surviving_bng = np.column_stack([surviving_e, surviving_n])

    surviving_grid_index: dict[tuple[int, int], int] = {
        (c['grid_col'], c['grid_row']): i for i, c in enumerate(surviving_cells)
    }
    hlc_lons, hlc_lats = to_wgs.transform(surviving_e, surviving_n)

    builder = MetapopulationGraphBuilder()
    builder.add_nodes(NodeSet(
        lats=hlc_lats,
        lons=hlc_lons,
        venue_id_lists=[[c['object_id']] for c in surviving_cells],
    ))
    for idx, cell in enumerate(surviving_cells):
        col, row = cell['grid_col'], cell['grid_row']
        for nb_key in ((col + 1, row), (col - 1, row), (col, row + 1), (col, row - 1)):
            nb_idx = surviving_grid_index.get(nb_key)
            if nb_idx is not None and nb_idx > idx:
                builder.add_edge(idx, nb_idx, 1.0)

    n_hlc_nodes = builder.n_nodes
    node_type   = np.zeros(n_hlc_nodes, dtype=np.int8)
    hlc_kdtree  = cKDTree(surviving_bng)

    # ── 6. Venue nodes + edges ────────────────────────────────────────────────
    log.info("Adding venue nodes and edges ...")
    n_venue_nodes = 0

    for sgu_data in sgu_scatter_data:
        ox       = sgu_data['ox']
        oy       = sgu_data['oy']
        sgu_e    = sgu_data['sgu_e']
        sgu_n    = sgu_data['sgu_n']
        selected = sgu_data['selected']
        n_select = len(selected)

        venue_lons, venue_lats = to_wgs.transform(sgu_e + ox, sgu_n + oy)
        node_start = builder.n_nodes
        builder.add_nodes(NodeSet(
            lats=venue_lats,
            lons=venue_lons,
            venue_id_lists=[[v.id] for v in selected],
        ))
        node_type   = np.append(node_type, np.ones(n_select, dtype=np.int8))
        n_venue_nodes += n_select

        # Venue-venue: Delaunay triangulation with max-distance filter
        points_2d = np.column_stack([ox, oy])
        if n_select >= 3:
            try:
                tri = Delaunay(points_2d)
                seen: set[tuple[int, int]] = set()
                for simplex in tri.simplices:
                    for ka, kb in ((0, 1), (0, 2), (1, 2)):
                        i, j = int(simplex[ka]), int(simplex[kb])
                        if i > j:
                            i, j = j, i
                        if (i, j) not in seen:
                            seen.add((i, j))
                            if np.hypot(ox[i] - ox[j], oy[i] - oy[j]) <= max_venue_dist_m:
                                builder.add_edge(node_start + i, node_start + j, 1.0)
            except Exception:
                pass
        elif n_select == 2:
            if np.hypot(ox[0] - ox[1], oy[0] - oy[1]) <= max_venue_dist_m:
                builder.add_edge(node_start, node_start + 1, 1.0)

        # Edge-venue → HLC: outward-cone constraint for n >= 3, nearest otherwise
        if n_select >= 3:
            _connect_hull_venues_to_hlc(
                node_start, ox, oy, sgu_e, sgu_n,
                surviving_bng, hlc_kdtree, builder, max_scatter_dist_m,
            )
        else:
            _connect_to_nearest_hlc(
                node_start, ox, oy, sgu_e, sgu_n,
                surviving_bng, hlc_kdtree, builder, max_scatter_dist_m,
            )

    log.info("  %d venue nodes", n_venue_nodes)
    log.info("  %d total nodes (%d HLC + %d venue)",
             builder.n_nodes, n_hlc_nodes, n_venue_nodes)

    # ── 7. Write HDF5 ─────────────────────────────────────────────────────────
    n_edges = len(builder._edges) // 2
    log.info("Writing %s (%d undirected edges) ...", output_h5, n_edges)
    export_hdf5(
        builder, output_h5,
        coord_system='WGS84',
        source_crs='EPSG:27700',
        n_hlc_nodes=n_hlc_nodes,
        n_hlc_deleted=len(deletion_set),
        n_venue_nodes=n_venue_nodes,
        max_venue_dist_m=max_venue_dist_m,
        max_scatter_dist_m=max_scatter_dist_m,
        seed=seed,
    )
    with h5py.File(output_h5, 'a') as f:
        f['nodes'].create_dataset('node_type', data=node_type, dtype=np.int8)
    log.info("Done.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _default_db_path() -> str:
    matches = glob.glob(DEFAULT_DB_GLOB)
    if not matches:
        raise FileNotFoundError(f"No .geodatabase file found matching {DEFAULT_DB_GLOB}")
    return matches[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world',            default=WORLD_H5,             help='Input world HDF5')
    parser.add_argument('--db',               default=None,                 help='Path to .geodatabase')
    parser.add_argument('--blocked',          default=DEFAULT_BLOCKED_CSV,  help='Blocked types CSV')
    parser.add_argument('--terrain',          default=_DEFAULT_TERRAIN_DIR, help='OS Terrain 50 tile directory')
    parser.add_argument('--out',              default=OUTPUT_H5,            help='Output HDF5')
    parser.add_argument('--max-venue-dist',   default=MAX_VENUE_DIST_M,    type=float,
                        help='Max venue-venue Delaunay edge distance (m)')
    parser.add_argument('--max-scatter-dist', default=MAX_SCATTER_DIST_M,  type=float,
                        help='Max edge-venue to HLC edge distance (m)')
    parser.add_argument('--seed',             default=SEED,                type=int)
    args = parser.parse_args()
    build(
        args.world,
        args.db or _default_db_path(),
        args.blocked,
        args.out,
        terrain_dir=args.terrain,
        max_venue_dist_m=args.max_venue_dist,
        max_scatter_dist_m=args.max_scatter_dist,
        seed=args.seed,
    )
