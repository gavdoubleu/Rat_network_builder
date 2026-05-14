#!/usr/bin/env python3
"""
Build an HLC rook-adjacency metapopulation graph.

Nodes = 500m x 500m grid cells from the National Historic Landscape
Characterisation (NHLC) geodatabase that pass three filters:
  1. DominantType not in blocked-types list (SQL)
  2. Secondary NHLC blocked-type coverage < HLC_RECLAMATION_THRESHOLD (Python)
  3. Cell centroid elevation > MIN_ELEVATION_M from OS Terrain 50 DEM (Python)

Edges = undirected rook adjacency (N/S/E/W only), weight 1.0.
Isolated nodes (zero allowed neighbours) are included.

Output = HDF5 via MetapopulationGraphBuilder / export_hdf5.

Usage
-----
  python build_hlc_graph.py [--db DB] [--blocked CSV] [--terrain DIR] [--out H5]
"""

import argparse
import csv
import glob
import io
import logging
import os
import re
import sqlite3
import zipfile

import numpy as np
import pyproj

from src.compartment_model_network_builder.graph_builder import MetapopulationGraphBuilder
from src.compartment_model_network_builder.node_sources import NodeSet
from src.compartment_model_network_builder.hdf5_export import export_hdf5

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

_DB_TABLE = (
    "NHLC_500___Natural_England___Historic_England___"
    "Association_of_Local_Government_Archaeological_Officers"
)
_SPINDEX_TABLE = (
    "st_spindex__NHLC_500___Natural_England___Historic_England___"
    "Association_of_Local_Government_Archaeological_Officers_SHAPE"
)

# Exclude cell if secondary blocked-type coverage meets or exceeds this fraction.
HLC_RECLAMATION_THRESHOLD = 0.30

# Exclude cells at or below this elevation (metres OD). Areas below 0m in
# modern England were inundated in medieval times; large-scale Fen drainage
# did not begin until the 1630s (Vermuyden / Bedford Level).
MIN_ELEVATION_M = 0.0

DEFAULT_DB_GLOB     = "data/*.geodatabase"
DEFAULT_BLOCKED_CSV = "data/unique_types/blocked_dominant_types.csv"
DEFAULT_TERRAIN_DIR = "../Terrain_map/terr50_gagg_gb/data"
DEFAULT_OUTPUT_H5   = "hlc_rook_graph.h5"


# ── DEM lookup ────────────────────────────────────────────────────────────────

class DemSampler:
    """Lazy-loading lookup over OS Terrain 50 10km ASC tiles (EPSG:27700)."""

    def __init__(self, terrain_dir: str):
        self._index: dict[tuple[int, int], str] = {}   # (xll, yll) -> zip path
        self._cache: dict[tuple[int, int], np.ndarray] = {}
        self._scan_tiles(terrain_dir)

    def _scan_tiles(self, terrain_dir: str) -> None:
        for zip_path in glob.glob(os.path.join(terrain_dir, '*', '*.zip')):
            try:
                with zipfile.ZipFile(zip_path) as zf:
                    asc_name = next(
                        n for n in zf.namelist() if n.upper().endswith('.ASC')
                    )
                    with zf.open(asc_name) as f:
                        header = {}
                        for _ in range(5):
                            parts = f.readline().decode().split()
                            header[parts[0].lower()] = float(parts[1])
                xll = int(header['xllcorner'])
                yll = int(header['yllcorner'])
                self._index[(xll, yll)] = zip_path
            except Exception:
                pass
        log.info("DemSampler: indexed %d tiles", len(self._index))

    def _load_tile(self, key: tuple[int, int]) -> np.ndarray | None:
        zip_path = self._index.get(key)
        if zip_path is None:
            return None
        with zipfile.ZipFile(zip_path) as zf:
            asc_name = next(n for n in zf.namelist() if n.upper().endswith('.ASC'))
            with zf.open(asc_name) as f:
                raw = f.read().decode('ascii')
        lines = raw.split('\n')
        data_str = ' '.join(lines[5:])
        data = np.fromstring(data_str, dtype=np.float32, sep=' ').reshape(200, 200)
        self._cache[key] = data
        return data

    def sample_batch(self, eastings: np.ndarray, northings: np.ndarray) -> np.ndarray:
        """Return elevation (m OD) for each point; NaN where no tile or NODATA."""
        eastings  = np.asarray(eastings,  dtype=np.float64)
        northings = np.asarray(northings, dtype=np.float64)
        elevations = np.full(len(eastings), np.nan, dtype=np.float32)

        xll_arr = (np.floor(eastings  / 10000) * 10000).astype(np.int64)
        yll_arr = (np.floor(northings / 10000) * 10000).astype(np.int64)

        for key in set(zip(xll_arr.tolist(), yll_arr.tolist())):
            xll, yll = key
            mask = (xll_arr == xll) & (yll_arr == yll)
            tile = self._cache.get(key) or self._load_tile(key)
            if tile is None:
                continue
            cols = np.clip(((eastings[mask]  - xll) / 50).astype(int), 0, 199)
            rows = np.clip((199 - (northings[mask] - yll) / 50).astype(int), 0, 199)
            elevations[mask] = tile[rows, cols]

        return elevations


# ── Filters ───────────────────────────────────────────────────────────────────

def load_blocked_types(csv_path: str) -> frozenset[str]:
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return frozenset(row['type'].upper() for row in reader)


def load_hlc_cells(db_path: str, blocked_types: frozenset[str]) -> list[dict]:
    """Return cells whose DominantType is not blocked, with centroids in BNG (EPSG:27700)."""
    conn = sqlite3.connect(db_path)
    placeholders = ','.join('?' * len(blocked_types))
    query = f"""
        SELECT t.OBJECTID, t.DominantType, s.minx, s.miny, t.AllNHLCTypes
        FROM [{_DB_TABLE}] t
        JOIN [{_SPINDEX_TABLE}] s ON s.pkid = t.OBJECTID
        WHERE UPPER(t.DominantType) NOT IN ({placeholders})
    """
    cursor = conn.execute(query, tuple(blocked_types))
    cells = [
        {
            'object_id':      row[0],
            'dominant_type':  row[1],
            'easting':        row[2] + 250.0,
            'northing':       row[3] + 250.0,
            'grid_col':       round(row[2] / 500),
            'grid_row':       round(row[3] / 500),
            'all_nhlc_types': row[4] or '',
        }
        for row in cursor
    ]
    conn.close()
    return cells


def _parse_nhlc_percentages(text: str) -> dict[str, float]:
    """Parse 'TYPE1 (pct1%); TYPE2 (pct2%); ...' into {TYPE: fraction}."""
    result = {}
    for match in re.finditer(r'([^;(]+?)\s*\((\d+\.?\d*)%\)', text):
        name = match.group(1).strip().upper()
        result[name] = float(match.group(2)) / 100.0
    return result


def _apply_secondary_blocklist(
    cells: list[dict],
    blocked_types: frozenset[str],
    threshold: float = HLC_RECLAMATION_THRESHOLD,
) -> list[dict]:
    """Remove cells where secondary blocked-type coverage >= threshold."""
    kept = []
    excluded = 0
    for cell in cells:
        percentages = _parse_nhlc_percentages(cell['all_nhlc_types'])
        blocked_coverage = sum(
            pct for name, pct in percentages.items() if name in blocked_types
        )
        if blocked_coverage >= threshold:
            excluded += 1
        else:
            kept.append(cell)
    log.info("  %d cells excluded by secondary blocklist (threshold=%.0f%%)",
             excluded, threshold * 100)
    return kept


def _apply_elevation_filter(
    cells: list[dict],
    dem: DemSampler,
    min_elev: float = MIN_ELEVATION_M,
) -> list[dict]:
    """Remove cells at or below min_elev metres OD, and cells with no DEM coverage."""
    eastings  = np.array([c['easting']  for c in cells], dtype=np.float64)
    northings = np.array([c['northing'] for c in cells], dtype=np.float64)
    elevations = dem.sample_batch(eastings, northings)

    keep_mask = (elevations > min_elev) & ~np.isnan(elevations)
    kept     = [c for c, keep in zip(cells, keep_mask) if keep]
    excluded = int((~keep_mask).sum())
    log.info("  %d cells excluded by elevation filter (<= %.1f m OD)", excluded, min_elev)
    return kept


# ── Graph builder ─────────────────────────────────────────────────────────────

def build_rook_graph(
    cells: list[dict],
    transformer: pyproj.Transformer,
) -> MetapopulationGraphBuilder:
    """Build rook-adjacency graph; convert centroids BNG -> WGS84."""
    grid_index: dict[tuple[int, int], int] = {
        (cell['grid_col'], cell['grid_row']): idx
        for idx, cell in enumerate(cells)
    }

    eastings  = np.array([c['easting']  for c in cells], dtype=np.float64)
    northings = np.array([c['northing'] for c in cells], dtype=np.float64)
    lons, lats = transformer.transform(eastings, northings)

    builder = MetapopulationGraphBuilder()
    builder.add_nodes(NodeSet(
        lats=lats,
        lons=lons,
        venue_id_lists=[[c['object_id']] for c in cells],
    ))

    for idx, cell in enumerate(cells):
        col, row = cell['grid_col'], cell['grid_row']
        for neighbour_key in (
            (col + 1, row), (col - 1, row),
            (col, row + 1), (col, row - 1),
        ):
            neighbour_idx = grid_index.get(neighbour_key)
            if neighbour_idx is not None and neighbour_idx > idx:
                builder.add_edge(idx, neighbour_idx, 1.0)

    return builder


def build(
    db_path: str,
    blocked_csv: str,
    output_h5: str,
    terrain_dir: str = DEFAULT_TERRAIN_DIR,
) -> None:
    log.info("Loading blocked types from %s ...", blocked_csv)
    blocked_types = load_blocked_types(blocked_csv)
    log.info("  %d blocked types", len(blocked_types))

    log.info("Loading HLC cells from %s ...", db_path)
    cells = load_hlc_cells(db_path, blocked_types)
    log.info("  %d cells after dominant-type filter", len(cells))

    cells = _apply_secondary_blocklist(cells, blocked_types)
    log.info("  %d cells after secondary filter", len(cells))

    log.info("Indexing DEM tiles from %s ...", terrain_dir)
    dem = DemSampler(terrain_dir)
    cells = _apply_elevation_filter(cells, dem)
    log.info("  %d cells after elevation filter", len(cells))

    transformer = pyproj.Transformer.from_crs(
        'EPSG:27700', 'EPSG:4326', always_xy=True
    )

    log.info("Building rook-adjacency graph ...")
    builder = build_rook_graph(cells, transformer)
    n_edges = len(builder._edges) // 2
    log.info("  %d nodes, %d undirected edges", builder.n_nodes, n_edges)

    log.info("Writing %s ...", output_h5)
    export_hdf5(
        builder, output_h5,
        coord_system='WGS84',
        source_crs='EPSG:27700',
        n_cells=len(cells),
        edge_weight=1.0,
        adjacency='rook_500m',
    )
    log.info("Done.")


def _default_db_path() -> str:
    matches = glob.glob(DEFAULT_DB_GLOB)
    if not matches:
        raise FileNotFoundError(f"No .geodatabase file found matching {DEFAULT_DB_GLOB}")
    return matches[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db',      default=None,                help='Path to .geodatabase file')
    parser.add_argument('--blocked', default=DEFAULT_BLOCKED_CSV, help='Path to blocked_dominant_types.csv')
    parser.add_argument('--terrain', default=DEFAULT_TERRAIN_DIR, help='OS Terrain 50 tile directory')
    parser.add_argument('--out',     default=DEFAULT_OUTPUT_H5,   help='Output HDF5 path')
    args = parser.parse_args()

    build(args.db or _default_db_path(), args.blocked, args.out, terrain_dir=args.terrain)
