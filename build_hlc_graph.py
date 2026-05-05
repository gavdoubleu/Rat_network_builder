#!/usr/bin/env python3
"""
Build an HLC rook-adjacency metapopulation graph.

Nodes = 500m x 500m grid cells from the National Historic Landscape
Characterisation (NHLC) geodatabase whose DominantType appears in
an allowed-types whitelist.

Edges = undirected rook adjacency (N/S/E/W only), weight 1.0.
Isolated nodes (zero allowed neighbours) are included.

Output = HDF5 via MetapopulationGraphBuilder / export_hdf5.

Usage
-----
  python build_hlc_graph.py [--db DB] [--types CSV] [--out H5]
"""

import argparse
import csv
import glob
import logging
import sqlite3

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

DEFAULT_DB_GLOB    = "data/*.geodatabase"
DEFAULT_TYPES_CSV  = "data/unique_types/allowed_types.csv"
DEFAULT_OUTPUT_H5  = "hlc_rook_graph.h5"


def load_allowed_types(csv_path: str) -> frozenset[str]:
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return frozenset(row['type'].upper() for row in reader)


def load_hlc_cells(db_path: str, allowed_types: frozenset[str]) -> list[dict]:
    """Return filtered cells with centroids and grid coords in BNG (EPSG:27700)."""
    conn = sqlite3.connect(db_path)
    placeholders = ','.join('?' * len(allowed_types))
    query = f"""
        SELECT t.OBJECTID, t.DominantType, s.minx, s.miny
        FROM [{_DB_TABLE}] t
        JOIN [{_SPINDEX_TABLE}] s ON s.pkid = t.OBJECTID
        WHERE t.DominantType IN ({placeholders})
    """
    cursor = conn.execute(query, tuple(allowed_types))
    cells = [
        {
            'object_id':    row[0],
            'dominant_type': row[1],
            'easting':      row[2] + 250.0,
            'northing':     row[3] + 250.0,
            'grid_col':     round(row[2] / 500),
            'grid_row':     round(row[3] / 500),
        }
        for row in cursor
    ]
    conn.close()
    return cells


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


def build(db_path: str, allowed_types_csv: str, output_h5: str) -> None:
    log.info("Loading allowed types from %s ...", allowed_types_csv)
    allowed_types = load_allowed_types(allowed_types_csv)
    log.info("  %d allowed types", len(allowed_types))

    log.info("Loading HLC cells from %s ...", db_path)
    cells = load_hlc_cells(db_path, allowed_types)
    log.info("  %d cells match allowed types", len(cells))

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
    parser.add_argument('--db',    default=None,             help='Path to .geodatabase file')
    parser.add_argument('--types', default=DEFAULT_TYPES_CSV, help='Path to allowed_types.csv')
    parser.add_argument('--out',   default=DEFAULT_OUTPUT_H5, help='Output HDF5 path')
    args = parser.parse_args()

    build(args.db or _default_db_path(), args.types, args.out)
